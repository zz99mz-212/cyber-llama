// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_feature_policy_bridge; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic KV feature -> policy/geometry bridge (R285).
// Classical CPU, C++17 standard-library-only. See header for scope/limits.

#include "cyber_llama/kv_feature_policy_bridge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>

namespace cyber_llama {
namespace kvbridge {

namespace {

constexpr double kPi = 3.14159265358979323846;

bool finite_num(double v) noexcept {
    return std::isfinite(v) != 0;
}

double clamp01(double v) noexcept {
    if (!(v > 0.0)) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

bool label_valid(const std::string & label) noexcept {
    return label == "SYNTHETIC" || label == "CAPTURED";
}

bool hex_lower_exact(const std::string & s, size_t expected_len) noexcept {
    if (s.size() != expected_len) return false;
    for (char ch : s) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
    }
    return true;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

std::string fmt_double(double v) {
    if (!finite_num(v)) return "0";
    if (v == 0.0) v = 0.0;
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(17) << v;
    return oss.str();
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20u) {
                    out += '?';
                } else {
                    out += ch;
                }
                break;
        }
    }
    return out;
}

KvBridgeStatus fail(std::string * reason, KvBridgeStatus status) {
    if (reason != nullptr) *reason = kv_bridge_status_reason(status);
    return status;
}

struct MappingFailure {
    KvBridgeStatus status = KvBridgeStatus::Ok;
    std::string reason;
};

MappingFailure map_feat_status(kvfeat::KvFeatStatus st) {
    MappingFailure m;
    switch (st) {
        case kvfeat::KvFeatStatus::Ok:
            m.status = KvBridgeStatus::Ok;
            m.reason = "OK";
            return m;
        case kvfeat::KvFeatStatus::NoDataMissing:
            m.status = KvBridgeStatus::NoDataMissing; break;
        case kvfeat::KvFeatStatus::NoDataEmpty:
            m.status = KvBridgeStatus::NoDataEmpty; break;
        case kvfeat::KvFeatStatus::NoDataNonFinite:
            m.status = KvBridgeStatus::NoDataNonFinite; break;
        case kvfeat::KvFeatStatus::NoDataShape:
            m.status = KvBridgeStatus::NoDataShape; break;
        case kvfeat::KvFeatStatus::NoDataBounds:
            m.status = KvBridgeStatus::NoDataBounds; break;
        case kvfeat::KvFeatStatus::NoDataInvalidConfig:
            m.status = KvBridgeStatus::NoDataInvalidConfig; break;
        case kvfeat::KvFeatStatus::NoDataInvalidInput:
            m.status = KvBridgeStatus::NoDataInvalidFeature; break;
        case kvfeat::KvFeatStatus::RedMalformedEnvelope:
            m.status = KvBridgeStatus::RedMalformedEnvelope; break;
        case kvfeat::KvFeatStatus::RedShaMismatch:
            m.status = KvBridgeStatus::RedShaMismatch; break;
        case kvfeat::KvFeatStatus::RedTamperedFeature:
            m.status = KvBridgeStatus::RedTamperedFeature; break;
        case kvfeat::KvFeatStatus::RedOverflow:
            m.status = KvBridgeStatus::RedOverflow; break;
        case kvfeat::KvFeatStatus::RedUnsupportedVersion:
            m.status = KvBridgeStatus::RedUnsupportedVersion; break;
        default:
            if (kvfeat::kv_feat_status_is_red(st)) {
                m.status = KvBridgeStatus::RedMalformedEnvelope;
            } else if (st == kvfeat::KvFeatStatus::NoDataZeroVariance ||
                       st == kvfeat::KvFeatStatus::NoDataSpectral) {
                m.status = KvBridgeStatus::NoDataMissingGeometry;
            } else {
                m.status = KvBridgeStatus::NoDataInvalidResult;
            }
            break;
    }
    m.reason = kv_bridge_status_reason(m.status);
    return m;
}

MappingFailure map_geom_status(kvgeom::KvGeomStatus st) {
    MappingFailure m;
    switch (st) {
        case kvgeom::KvGeomStatus::Ok:
            m.status = KvBridgeStatus::Ok;
            m.reason = "OK";
            return m;
        case kvgeom::KvGeomStatus::RedImpossibleBudget:
            m.status = KvBridgeStatus::RedImpossibleBudget; break;
        case kvgeom::KvGeomStatus::RedConstraintConflict:
            m.status = KvBridgeStatus::RedConstraintConflict; break;
        case kvgeom::KvGeomStatus::NoDataMissing:
            m.status = KvBridgeStatus::NoDataMissing; break;
        case kvgeom::KvGeomStatus::NoDataNonFinite:
            m.status = KvBridgeStatus::NoDataNonFinite; break;
        case kvgeom::KvGeomStatus::NoDataInvalid:
            m.status = KvBridgeStatus::NoDataInvalidFeature; break;
        case kvgeom::KvGeomStatus::NoDataTampered:
            m.status = KvBridgeStatus::RedTamperedReceipt; break;
        case kvgeom::KvGeomStatus::NoDataEmpty:
            m.status = KvBridgeStatus::NoDataEmpty; break;
        case kvgeom::KvGeomStatus::NoDataNoCommonRate:
            m.status = KvBridgeStatus::NoDataInvalidFeature; break;
        case kvgeom::KvGeomStatus::NoDataOversized:
            m.status = KvBridgeStatus::NoDataBounds; break;
    }
    m.reason = kv_bridge_status_reason(m.status);
    return m;
}

bool close_rel(double a, double b, double tol) noexcept {
    if (!finite_num(a) || !finite_num(b)) return false;
    const double d = std::fabs(a - b);
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return d <= tol * scale;
}

bool block_features_valid(const kvfeat::KvFeatBlockFeatures & b,
                          std::string & why) {
    const double bounded[] = {
        b.effective_rank, b.spectral_entropy, b.participation_ratio,
        b.stable_rank, b.numerical_rank, b.top1_energy, b.top2_energy,
        b.top4_energy, b.top8_energy, b.topk_energy,
        b.outlier_channel_ratio, b.outlier_coordinate_ratio,
        b.value_entropy, b.variance_cv, b.row_variance_cv,
        b.dynamic_range_rel, b.zero_ratio, b.sparsity_ratio,
        b.attention_sensitivity, b.attention_energy_tv, b.attention_entropy,
        b.token_norm_cv, b.head_sharing,
    };
    for (double v : bounded) {
        if (!finite_num(v)) {
            why = "NODATA:non-finite";
            return false;
        }
        if (v < 0.0 || v > 1.0) {
            why = "NODATA:invalid-feature";
            return false;
        }
    }
    const double raw[] = {
        b.mean_abs, b.rms, b.variance, b.dynamic_range, b.max_abs,
    };
    for (double v : raw) {
        if (!finite_num(v)) {
            why = "NODATA:non-finite";
            return false;
        }
        if (v < 0.0) {
            why = "NODATA:invalid-feature";
            return false;
        }
    }
    return true;
}

bool block_spectrum_consistent(const kvfeat::KvFeatBlockFeatures & b,
                               std::string & why) {
    if (b.normalized_eigenvalues.empty() ||
        b.normalized_eigenvalues.size() > 65536u) {
        why = "NODATA:invalid-feature";
        return false;
    }
    long double total = 0.0L;
    for (size_t i = 0; i < b.normalized_eigenvalues.size(); ++i) {
        const double v = b.normalized_eigenvalues[i];
        if (!finite_num(v)) {
            why = "NODATA:non-finite";
            return false;
        }
        if (v < 0.0) {
            why = "NODATA:invalid-feature";
            return false;
        }
        if (i > 0 && v > b.normalized_eigenvalues[i - 1] + 1e-12) {
            why = "NODATA:invalid-feature";
            return false;
        }
        total += static_cast<long double>(v);
    }
    if (!(total > 0.0L)) {
        why = "NODATA:invalid-feature";
        return false;
    }
    const size_t m = b.normalized_eigenvalues.size();
    long double h = 0.0L, sumsq = 0.0L;
    for (double v : b.normalized_eigenvalues) {
        const long double p = static_cast<long double>(v) / total;
        if (p > 0.0L) h -= p * std::log(p);
        sumsq += p * p;
    }
    if (!(sumsq > 0.0L)) {
        why = "NODATA:invalid-feature";
        return false;
    }
    const long double log_m = std::log(static_cast<long double>(m));
    const double entropy = (m > 1)
            ? static_cast<double>(h / log_m)
            : 0.0;
    const double eff = clamp01(static_cast<double>(
            std::exp(h) / static_cast<long double>(m)));
    const double pr = clamp01(static_cast<double>(
            (1.0L / sumsq) / static_cast<long double>(m)));
    if (!close_rel(entropy, b.spectral_entropy, 1e-6) ||
        !close_rel(eff, b.effective_rank, 1e-6) ||
        !close_rel(pr, b.participation_ratio, 1e-6)) {
        why = "NODATA:invalid-feature";
        return false;
    }
    return true;
}

void fill_block_vector(const kvfeat::KvFeatBlockFeatures & b,
                       std::array<double, kvfeat::kKvFeatVectorDim> & vec) {
    vec.fill(0.0);
    const auto set = [&](kvfeat::KvFeatDim d, double v) {
        vec[kvfeat::kv_feat_dim_index(d)] = clamp01(v);
    };
    set(kvfeat::KvFeatDim::EffectiveRank, b.effective_rank);
    set(kvfeat::KvFeatDim::SpectralEntropy, b.spectral_entropy);
    set(kvfeat::KvFeatDim::ParticipationRatio, b.participation_ratio);
    set(kvfeat::KvFeatDim::StableRank, b.stable_rank);
    set(kvfeat::KvFeatDim::Top1Energy, b.top1_energy);
    set(kvfeat::KvFeatDim::Top2Energy, b.top2_energy);
    set(kvfeat::KvFeatDim::Top4Energy, b.top4_energy);
    set(kvfeat::KvFeatDim::Top8Energy, b.top8_energy);
    set(kvfeat::KvFeatDim::TopKEnergy, b.topk_energy);
    set(kvfeat::KvFeatDim::NumericalRank, b.numerical_rank);
    set(kvfeat::KvFeatDim::OutlierChannelRatio, b.outlier_channel_ratio);
    set(kvfeat::KvFeatDim::OutlierCoordinateRatio, b.outlier_coordinate_ratio);
    set(kvfeat::KvFeatDim::ValueEntropy, b.value_entropy);
    set(kvfeat::KvFeatDim::VarianceCV, b.variance_cv);
    set(kvfeat::KvFeatDim::RowVarianceCV, b.row_variance_cv);
    set(kvfeat::KvFeatDim::DynamicRangeRel, b.dynamic_range_rel);
    set(kvfeat::KvFeatDim::ZeroRatio, b.zero_ratio);
    set(kvfeat::KvFeatDim::SparsityRatio, b.sparsity_ratio);
    set(kvfeat::KvFeatDim::AttentionSensitivity, b.attention_sensitivity);
    set(kvfeat::KvFeatDim::AttentionEnergyTV, b.attention_energy_tv);
    set(kvfeat::KvFeatDim::AttentionEntropy, b.attention_entropy);
    set(kvfeat::KvFeatDim::TokenNormCV, b.token_norm_cv);
}

// Verifies the extractor result, its canonical receipt, shape bookkeeping and
// block-to-aggregate/spectrum consistency. This catches block-level tamper the
// extractor's canonical JSON does not itself cover (eigenvalues/blocks).
MappingFailure check_feature_result(const kvfeat::KvFeatResult & result) {
    MappingFailure m;
    if (result.status != kvfeat::KvFeatStatus::Ok) {
        m = map_feat_status(result.status);
        if (m.status == KvBridgeStatus::Ok) {
            m.status = KvBridgeStatus::NoDataInvalidResult;
            m.reason = kv_bridge_status_reason(m.status);
        }
        return m;
    }
    if (!label_valid(result.source_label)) {
        m.status = KvBridgeStatus::NoDataInvalidResult;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    if (result.canonical_json.empty() || result.sha256.empty()) {
        m.status = KvBridgeStatus::RedMalformedEnvelope;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    for (double v : result.feature_vector) {
        if (!finite_num(v)) {
            m.status = KvBridgeStatus::NoDataNonFinite;
            m.reason = kv_bridge_status_reason(m.status);
            return m;
        }
    }
    if (!finite_num(result.mean_abs) || !finite_num(result.rms) ||
        !finite_num(result.variance) || !finite_num(result.dynamic_range)) {
        m.status = KvBridgeStatus::NoDataNonFinite;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    std::string vr;
    const kvfeat::KvFeatStatus vst =
            kvfeat::kv_feat_verify_result_receipt(result, &vr);
    if (vst != kvfeat::KvFeatStatus::Ok) {
        m = map_feat_status(vst);
        return m;
    }
    if (result.reason != "OK") {
        m.status = KvBridgeStatus::NoDataInvalidResult;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    if (result.layers == 0 || result.tokens == 0 ||
        result.heads == 0 || result.head_dim == 0) {
        m.status = KvBridgeStatus::NoDataShape;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    if (result.layers > kvfeat::kKvFeatMaxLayers ||
        result.tokens > kvfeat::kKvFeatMaxRows ||
        result.heads > kvfeat::kKvFeatMaxHeads ||
        result.head_dim > kvfeat::kKvFeatMaxHeadDim) {
        m.status = KvBridgeStatus::NoDataBounds;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    uint64_t cols_u64 = 0;
    if (!mul_u64(result.heads, result.head_dim, cols_u64) ||
        cols_u64 > kvfeat::kKvFeatMaxCols ||
        cols_u64 > std::numeric_limits<uint32_t>::max()) {
        m.status = KvBridgeStatus::NoDataBounds;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    const uint32_t cols = static_cast<uint32_t>(cols_u64);
    if (result.blocks.empty() || result.blocks.size() > kKvBridgeMaxBlocks) {
        m.status = KvBridgeStatus::NoDataShape;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    bool matrix_like = false;
    if (result.layers == 1u && result.blocks.size() == 1u) {
        matrix_like = true;
    } else if (result.blocks.size() ==
               static_cast<size_t>(result.layers) * 2u) {
        matrix_like = false;
    } else {
        m.status = KvBridgeStatus::NoDataShape;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }

    std::array<double, kvfeat::kKvFeatVectorDim> mean_vec{};
    mean_vec.fill(0.0);
    bool any_head_sharing = false;
    long double hs_sum = 0.0L;
    uint32_t hs_count = 0;
    bool any_attention = false;
    bool all_attention = true;
    long double sum_mean_abs = 0.0L, sum_rms = 0.0L;
    long double sum_var = 0.0L, sum_range = 0.0L;

    for (size_t i = 0; i < result.blocks.size(); ++i) {
        const kvfeat::KvFeatBlockFeatures & b = result.blocks[i];
        if (b.rows != result.tokens || b.cols != cols ||
            b.heads != result.heads || b.head_dim != result.head_dim) {
            m.status = KvBridgeStatus::NoDataShape;
            m.reason = kv_bridge_status_reason(m.status);
            return m;
        }
        if (matrix_like) {
            if (b.layer != 0u || b.stream != kvfeat::KvFeatStream::Key) {
                m.status = KvBridgeStatus::NoDataShape;
                m.reason = kv_bridge_status_reason(m.status);
                return m;
            }
        } else {
            const uint32_t expect_layer = static_cast<uint32_t>(i / 2u);
            const kvfeat::KvFeatStream expect_stream =
                    (i % 2u == 0) ? kvfeat::KvFeatStream::Key
                                  : kvfeat::KvFeatStream::Value;
            if (b.layer != expect_layer || b.stream != expect_stream) {
                m.status = KvBridgeStatus::NoDataShape;
                m.reason = kv_bridge_status_reason(m.status);
                return m;
            }
        }
        std::string bw;
        if (!block_features_valid(b, bw)) {
            m.status = (bw.find("non-finite") != std::string::npos)
                               ? KvBridgeStatus::NoDataNonFinite
                               : KvBridgeStatus::NoDataInvalidFeature;
            m.reason = bw;
            return m;
        }
        if (!block_spectrum_consistent(b, bw)) {
            m.status = (bw.find("non-finite") != std::string::npos)
                               ? KvBridgeStatus::NoDataNonFinite
                               : KvBridgeStatus::NoDataInvalidFeature;
            m.reason = bw;
            return m;
        }
        std::array<double, kvfeat::kKvFeatVectorDim> bv{};
        fill_block_vector(b, bv);

        if (matrix_like) {
            mean_vec = bv;
        } else {
            for (size_t k = 0; k < static_cast<size_t>(
                                       kvfeat::KvFeatDim::HeadSharing); ++k) {
                mean_vec[k] += bv[k];
            }
        }
        if (b.head_sharing_available) {
            any_head_sharing = true;
            hs_sum += static_cast<long double>(b.head_sharing);
            ++hs_count;
        }
        any_attention = any_attention || b.attention_present;
        all_attention = all_attention && b.attention_present;
        sum_mean_abs += static_cast<long double>(b.mean_abs);
        sum_rms += static_cast<long double>(b.rms);
        sum_var += static_cast<long double>(b.variance);
        sum_range += static_cast<long double>(b.dynamic_range);
    }

    if (!matrix_like) {
        const double inv = 1.0 / static_cast<double>(result.blocks.size());
        for (size_t k = 0; k < static_cast<size_t>(
                                   kvfeat::KvFeatDim::HeadSharing); ++k) {
            mean_vec[k] *= inv;
        }
    }
    double expected_hs = 0.0;
    if (any_head_sharing && hs_count > 0) {
        expected_hs = clamp01(static_cast<double>(
                hs_sum / static_cast<long double>(hs_count)));
    }
    if (any_head_sharing) {
        mean_vec[static_cast<size_t>(kvfeat::KvFeatDim::HeadSharing)] =
                expected_hs;
    }
    if (any_head_sharing != result.head_sharing_available) {
        m.status = KvBridgeStatus::NoDataInvalidFeature;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    const bool expected_attention = matrix_like
            ? any_attention
            : (any_attention && all_attention);
    if (expected_attention != result.attention_available) {
        m.status = KvBridgeStatus::NoDataInvalidFeature;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    for (size_t k = 0; k < static_cast<size_t>(
                               kvfeat::KvFeatDim::HeadSharing); ++k) {
        if (!close_rel(mean_vec[k], result.feature_vector[k], 1e-8)) {
            m.status = KvBridgeStatus::NoDataInvalidFeature;
            m.reason = kv_bridge_status_reason(m.status);
            return m;
        }
    }
    if (any_head_sharing &&
        !close_rel(expected_hs, result.feature_vector[
                           static_cast<size_t>(kvfeat::KvFeatDim::HeadSharing)],
                   1e-8)) {
        m.status = KvBridgeStatus::NoDataInvalidFeature;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    const long double inv_blocks =
            1.0L / static_cast<long double>(result.blocks.size());
    const double exp_mean_abs =
            static_cast<double>(sum_mean_abs * inv_blocks);
    const double exp_rms = static_cast<double>(sum_rms * inv_blocks);
    const double exp_var = static_cast<double>(sum_var * inv_blocks);
    const double exp_range = static_cast<double>(sum_range * inv_blocks);
    if (!close_rel(exp_mean_abs, result.mean_abs, 1e-8) ||
        !close_rel(exp_rms, result.rms, 1e-8) ||
        !close_rel(exp_var, result.variance, 1e-8) ||
        !close_rel(exp_range, result.dynamic_range, 1e-8)) {
        m.status = KvBridgeStatus::NoDataInvalidFeature;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    for (double v : result.feature_vector) {
        if (!finite_num(v)) {
            m.status = KvBridgeStatus::NoDataNonFinite;
            m.reason = kv_bridge_status_reason(m.status);
            return m;
        }
        if (v < 0.0 || v > 1.0) {
            m.status = KvBridgeStatus::NoDataInvalidFeature;
            m.reason = kv_bridge_status_reason(m.status);
            return m;
        }
    }
    m.status = KvBridgeStatus::Ok;
    m.reason = "OK";
    return m;
}

KvBridgeStatus compute_block_bytes(const kvfeat::KvFeatResult & result,
                                   const KvBridgeConfig & config,
                                   uint64_t & out_bytes,
                                   std::string * reason) {
    uint64_t total = 0;
    for (const kvfeat::KvFeatBlockFeatures & b : result.blocks) {
        uint64_t elems = 0;
        if (!mul_u64(b.rows, b.cols, elems) ||
            !mul_u64(elems, config.raw_element_bytes, elems)) {
            return fail(reason, KvBridgeStatus::RedOverflow);
        }
        if (!add_u64(total, elems, total)) {
            return fail(reason, KvBridgeStatus::RedOverflow);
        }
    }
    if (total == 0) return fail(reason, KvBridgeStatus::NoDataShape);
    out_bytes = total;
    return KvBridgeStatus::Ok;
}

KvBridgeStatus build_policy_mapping(const kvfeat::KvFeatResult & result,
                                    const kvpolicy::KvPolicyFeatures & features,
                                    uint32_t blocks_used,
                                    KvPolicyFeatureMapping & out,
                                    std::string * reason) {
    const std::string cj =
            kv_bridge_policy_features_canonical_json(features);
    if (cj.empty()) {
        return fail(reason, KvBridgeStatus::NoDataInvalidFeature);
    }
    out = KvPolicyFeatureMapping{};
    out.status = KvBridgeStatus::Ok;
    out.reason = "OK";
    out.features = features;
    out.source_label = result.source_label;
    out.feature_sha256 = result.sha256;
    out.canonical_json = cj;
    out.policy_features_sha256 = kvfeat::kv_feat_sha256_hex(cj);
    out.blocks_used = blocks_used;
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Status / metadata / hashing
// -----------------------------------------------------------------------------

const char * kv_bridge_execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * kv_bridge_scope_note() noexcept {
    return "Classical CPU deterministic KV feature->policy/geometry bridge; "
           "no quantum algorithm, speedup or hardware claim. SYNTHETIC/CAPTURED "
           "labels are provenance metadata; receipts are tamper-evident SHA-256 "
           "digests, not authenticated signatures.";
}

std::string kv_bridge_sha256_hex(const std::string & bytes) {
    return kvfeat::kv_feat_sha256_hex(bytes);
}

const char * kv_bridge_status_reason(KvBridgeStatus status) noexcept {
    switch (status) {
        case KvBridgeStatus::Ok: return "OK";
        case KvBridgeStatus::NoDataMissing: return "NODATA:missing-input";
        case KvBridgeStatus::NoDataEmpty: return "NODATA:empty-input";
        case KvBridgeStatus::NoDataNonFinite: return "NODATA:non-finite";
        case KvBridgeStatus::NoDataShape: return "NODATA:incompatible-shape";
        case KvBridgeStatus::NoDataInvalidFeature: return "NODATA:invalid-feature";
        case KvBridgeStatus::NoDataInvalidConfig: return "NODATA:invalid-config";
        case KvBridgeStatus::NoDataInvalidResult: return "NODATA:invalid-result";
        case KvBridgeStatus::NoDataMissingAttention: return "NODATA:missing-attention";
        case KvBridgeStatus::NoDataMissingHeadSharing: return "NODATA:missing-head-sharing";
        case KvBridgeStatus::NoDataMissingOverlap: return "NODATA:missing-overlap";
        case KvBridgeStatus::NoDataMissingGeometry: return "NODATA:missing-geometry";
        case KvBridgeStatus::NoDataInvalidTrial: return "NODATA:invalid-trial";
        case KvBridgeStatus::NoDataInvalidRecord: return "NODATA:invalid-record";
        case KvBridgeStatus::NoDataInsufficient: return "NODATA:insufficient-records";
        case KvBridgeStatus::NoDataUnsupportedAction: return "NODATA:unsupported-action";
        case KvBridgeStatus::NoDataBounds: return "NODATA:bounds-exceeded";
        case KvBridgeStatus::RedTamperedFeature: return "RED:tampered-feature";
        case KvBridgeStatus::RedShaMismatch: return "RED:sha-mismatch";
        case KvBridgeStatus::RedMalformedEnvelope: return "RED:malformed-envelope";
        case KvBridgeStatus::RedInvalidProvenance: return "RED:invalid-provenance";
        case KvBridgeStatus::RedTamperedReceipt: return "RED:tampered-receipt";
        case KvBridgeStatus::RedOverflow: return "RED:overflow-guard";
        case KvBridgeStatus::RedInvalidModel: return "RED:invalid-model";
        case KvBridgeStatus::RedUnsupportedVersion: return "RED:unsupported-version";
        case KvBridgeStatus::RedImpossibleBudget: return "RED:impossible-budget";
        case KvBridgeStatus::RedConstraintConflict: return "RED:constraint-conflict";
    }
    return "NODATA:invalid-result";
}

bool kv_bridge_status_ok(KvBridgeStatus status) noexcept {
    return status == KvBridgeStatus::Ok;
}

bool kv_bridge_status_is_nodata(KvBridgeStatus status) noexcept {
    const int32_t v = static_cast<int32_t>(status);
    return v < 0 && v > -20;
}

bool kv_bridge_status_is_red(KvBridgeStatus status) noexcept {
    return static_cast<int32_t>(status) <= -20;
}

bool kv_bridge_config_valid(const KvBridgeConfig & config,
                            std::string * reason) noexcept {
    if (config.raw_element_bytes < 1 || config.raw_element_bytes > 8) {
        if (reason != nullptr) *reason = "NODATA:invalid-config";
        return false;
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// Policy feature mapping
// -----------------------------------------------------------------------------

std::string kv_bridge_policy_features_canonical_json(
        const kvpolicy::KvPolicyFeatures & features) {
    if (!kvpolicy::kv_policy_features_valid(features, nullptr)) {
        return std::string();
    }
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"schema\":\"kvbridge-policy-features-v1\""
        << ",\"effective_rank\":" << fmt_double(features.effective_rank)
        << ",\"energy_concentration\":" << fmt_double(features.energy_concentration)
        << ",\"outlier_ratio\":" << fmt_double(features.outlier_ratio)
        << ",\"entropy\":" << fmt_double(features.entropy)
        << ",\"head_sharing\":" << fmt_double(features.head_sharing)
        << ",\"attention_sensitivity\":" << fmt_double(features.attention_sensitivity)
        << ",\"block_bytes\":" << features.block_bytes
        << "}";
    if (!oss.good()) return std::string();
    return oss.str();
}

std::string kv_bridge_policy_features_sha256(
        const kvpolicy::KvPolicyFeatures & features) {
    const std::string j =
            kv_bridge_policy_features_canonical_json(features);
    if (j.empty()) return std::string();
    return kvfeat::kv_feat_sha256_hex(j);
}

KvBridgeStatus kv_bridge_policy_features_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        KvPolicyFeatureMapping & out,
        std::string * reason) {
    out = KvPolicyFeatureMapping{};
    if (!kv_bridge_config_valid(config, reason)) {
        out.status = KvBridgeStatus::NoDataInvalidConfig;
        out.reason = kv_bridge_status_reason(out.status);
        return out.status;
    }
    MappingFailure vf = check_feature_result(result);
    if (vf.status != KvBridgeStatus::Ok) {
        out.status = vf.status;
        out.reason = vf.reason;
        if (reason != nullptr) *reason = vf.reason;
        return vf.status;
    }
    if (!result.head_sharing_available) {
        out.status = KvBridgeStatus::NoDataMissingHeadSharing;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    if (!result.attention_available) {
        out.status = KvBridgeStatus::NoDataMissingAttention;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    const auto at = [&](kvfeat::KvFeatDim d) {
        return result.feature_vector[kvfeat::kv_feat_dim_index(d)];
    };
    kvpolicy::KvPolicyFeatures f;
    f.effective_rank = at(kvfeat::KvFeatDim::EffectiveRank);
    f.energy_concentration = at(kvfeat::KvFeatDim::TopKEnergy);
    f.outlier_ratio = at(kvfeat::KvFeatDim::OutlierChannelRatio);
    f.entropy = at(kvfeat::KvFeatDim::SpectralEntropy);
    f.head_sharing = at(kvfeat::KvFeatDim::HeadSharing);
    f.attention_sensitivity = at(kvfeat::KvFeatDim::AttentionSensitivity);
    uint64_t bytes = 0;
    const KvBridgeStatus bst = compute_block_bytes(result, config, bytes, reason);
    if (bst != KvBridgeStatus::Ok) {
        out.status = bst;
        out.reason = kv_bridge_status_reason(bst);
        return bst;
    }
    f.block_bytes = bytes;
    if (!kvpolicy::kv_policy_features_valid(f, reason)) {
        out.status = KvBridgeStatus::NoDataInvalidFeature;
        out.reason = kv_bridge_status_reason(out.status);
        return out.status;
    }
    const KvBridgeStatus mst = build_policy_mapping(
            result, f, static_cast<uint32_t>(result.blocks.size()), out, reason);
    if (mst != KvBridgeStatus::Ok) {
        out.status = mst;
        out.reason = kv_bridge_status_reason(mst);
    }
    return mst;
}

KvBridgeStatus kv_bridge_naive_policy_features_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        KvPolicyFeatureMapping & out,
        std::string * reason) {
    out = KvPolicyFeatureMapping{};
    if (!kv_bridge_config_valid(config, reason)) {
        out.status = KvBridgeStatus::NoDataInvalidConfig;
        out.reason = kv_bridge_status_reason(out.status);
        return out.status;
    }
    MappingFailure vf = check_feature_result(result);
    if (vf.status != KvBridgeStatus::Ok) {
        out.status = vf.status;
        out.reason = vf.reason;
        if (reason != nullptr) *reason = vf.reason;
        return vf.status;
    }
    const auto squash = [](double x) -> double {
        if (!finite_num(x) || x <= 0.0) return 0.0;
        const double d = 1.0 + x;
        if (!finite_num(d)) return 1.0;
        return clamp01(x / d);
    };
    kvpolicy::KvPolicyFeatures f;
    f.effective_rank = squash(result.rms);
    f.energy_concentration = squash(result.dynamic_range);
    f.outlier_ratio = squash(result.variance);
    f.entropy = squash(result.mean_abs);
    f.head_sharing = 0.0;
    f.attention_sensitivity = 0.0;
    uint64_t bytes = 0;
    const KvBridgeStatus bst = compute_block_bytes(result, config, bytes, reason);
    if (bst != KvBridgeStatus::Ok) {
        out.status = bst;
        out.reason = kv_bridge_status_reason(bst);
        return bst;
    }
    f.block_bytes = bytes;
    if (!kvpolicy::kv_policy_features_valid(f, reason)) {
        out.status = KvBridgeStatus::NoDataInvalidFeature;
        out.reason = kv_bridge_status_reason(out.status);
        return out.status;
    }
    const KvBridgeStatus mst = build_policy_mapping(
            result, f, static_cast<uint32_t>(result.blocks.size()), out, reason);
    if (mst != KvBridgeStatus::Ok) {
        out.status = mst;
        out.reason = kv_bridge_status_reason(mst);
    }
    return mst;
}

// -----------------------------------------------------------------------------
// Trials, bound records, model provenance
// -----------------------------------------------------------------------------

bool kv_bridge_codec_trial_valid(const KvBridgeCodecTrial & trial,
                                 uint64_t block_bytes,
                                 std::string * reason) noexcept {
    if (!kvpolicy::kv_policy_action_valid(trial.action)) {
        if (reason != nullptr) *reason = "NODATA:invalid-trial";
        return false;
    }
    if (!finite_num(trial.measured_error) || !finite_num(trial.weight)) {
        if (reason != nullptr) *reason = "NODATA:non-finite";
        return false;
    }
    if (trial.measured_error < 0.0 || trial.measured_error > 1.0 ||
        trial.encoded_bytes == 0 || !(trial.weight > 0.0)) {
        if (reason != nullptr) *reason = "NODATA:invalid-trial";
        return false;
    }
    if (trial.action == kvpolicy::KvPolicyActionId::Lossless) {
        if (trial.measured_error > 1e-12) {
            if (reason != nullptr) *reason = "NODATA:invalid-trial";
            return false;
        }
        if (block_bytes != 0 && trial.encoded_bytes != block_bytes) {
            if (reason != nullptr) *reason = "NODATA:invalid-trial";
            return false;
        }
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

KvBridgeStatus kv_bridge_bound_records_from_trials(
        const kvfeat::KvFeatResult & result,
        const std::vector<KvBridgeCodecTrial> & trials,
        const KvBridgeConfig & config,
        std::vector<KvBridgeBoundRecord> & out,
        std::string * reason) {
    out.clear();
    KvPolicyFeatureMapping mapping;
    const KvBridgeStatus mst = kv_bridge_policy_features_from_result(
            result, config, mapping, reason);
    if (mst != KvBridgeStatus::Ok) return mst;
    if (trials.empty()) {
        return fail(reason, KvBridgeStatus::NoDataInsufficient);
    }
    std::array<bool, kvpolicy::kKvPolicyActionCount> seen{};
    seen.fill(false);
    std::vector<KvBridgeBoundRecord> records;
    records.reserve(trials.size());
    for (const KvBridgeCodecTrial & t : trials) {
        std::string tr;
        if (!kv_bridge_codec_trial_valid(t, mapping.features.block_bytes, &tr)) {
            if (reason != nullptr) *reason = tr;
            if (tr.find("non-finite") != std::string::npos) {
                return KvBridgeStatus::NoDataNonFinite;
            }
            return KvBridgeStatus::NoDataInvalidTrial;
        }
        const size_t idx = static_cast<size_t>(t.action);
        if (seen[idx]) {
            return fail(reason, KvBridgeStatus::NoDataInvalidTrial);
        }
        seen[idx] = true;
        KvBridgeBoundRecord br;
        br.record.features = mapping.features;
        br.record.action = t.action;
        br.record.measured_error = t.measured_error;
        br.record.encoded_bytes = t.encoded_bytes;
        br.record.weight = t.weight;
        std::string vr;
        if (!kvpolicy::kv_policy_record_valid(br.record, &vr)) {
            if (vr.find("non-finite") != std::string::npos) {
                return fail(reason, KvBridgeStatus::NoDataNonFinite);
            }
            return fail(reason, KvBridgeStatus::NoDataInvalidRecord);
        }
        br.feature_sha256 = result.sha256;
        br.source_label = result.source_label;
        records.push_back(std::move(br));
    }
    out = std::move(records);
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

KvBridgeStatus kv_bridge_bound_record_from_trial(
        const kvfeat::KvFeatResult & result,
        const KvBridgeCodecTrial & trial,
        const KvBridgeConfig & config,
        KvBridgeBoundRecord & out,
        std::string * reason) {
    std::vector<KvBridgeCodecTrial> trials;
    trials.push_back(trial);
    std::vector<KvBridgeBoundRecord> records;
    const KvBridgeStatus st = kv_bridge_bound_records_from_trials(
            result, trials, config, records, reason);
    if (st != KvBridgeStatus::Ok) {
        out = KvBridgeBoundRecord{};
        return st;
    }
    out = records.front();
    return KvBridgeStatus::Ok;
}

namespace {

KvBridgeStatus validate_bound_record(const KvBridgeBoundRecord & br,
                                     std::string * reason) {
    if (!hex_lower_exact(br.feature_sha256, 64) ||
        !label_valid(br.source_label)) {
        return fail(reason, KvBridgeStatus::RedInvalidProvenance);
    }
    std::string vr;
    if (!kvpolicy::kv_policy_record_valid(br.record, &vr)) {
        if (vr.find("non-finite") != std::string::npos) {
            return fail(reason, KvBridgeStatus::NoDataNonFinite);
        }
        return fail(reason, KvBridgeStatus::NoDataInvalidRecord);
    }
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

std::string bound_records_canonical_json(
        const std::vector<KvBridgeBoundRecord> & bound) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"schema\":\"kvbridge-bound-records-v1\",\"count\":"
        << bound.size() << ",\"records\":[";
    for (size_t i = 0; i < bound.size(); ++i) {
        const KvBridgeBoundRecord & br = bound[i];
        const kvpolicy::KvPolicyRecord & r = br.record;
        if (i) oss << ",";
        oss << "{\"feature_sha256\":\"" << br.feature_sha256
            << "\",\"source_label\":\"" << json_escape(br.source_label)
            << "\",\"action\":" << static_cast<unsigned>(r.action)
            << ",\"action_name\":\"" << kvpolicy::kv_policy_action_name(r.action)
            << "\",\"effective_rank\":" << fmt_double(r.features.effective_rank)
            << ",\"energy_concentration\":"
            << fmt_double(r.features.energy_concentration)
            << ",\"outlier_ratio\":" << fmt_double(r.features.outlier_ratio)
            << ",\"entropy\":" << fmt_double(r.features.entropy)
            << ",\"head_sharing\":" << fmt_double(r.features.head_sharing)
            << ",\"attention_sensitivity\":"
            << fmt_double(r.features.attention_sensitivity)
            << ",\"block_bytes\":" << r.features.block_bytes
            << ",\"measured_error\":" << fmt_double(r.measured_error)
            << ",\"encoded_bytes\":" << r.encoded_bytes
            << ",\"weight\":" << fmt_double(r.weight)
            << "}";
    }
    oss << "]}";
    if (!oss.good()) return std::string();
    return oss.str();
}

} // namespace

KvBridgeStatus kv_bridge_plain_records(
        const std::vector<KvBridgeBoundRecord> & bound,
        std::vector<kvpolicy::KvPolicyRecord> & out,
        std::string * reason) {
    out.clear();
    if (bound.empty()) {
        return fail(reason, KvBridgeStatus::NoDataInsufficient);
    }
    std::vector<kvpolicy::KvPolicyRecord> records;
    records.reserve(bound.size());
    for (const KvBridgeBoundRecord & br : bound) {
        const KvBridgeStatus st = validate_bound_record(br, reason);
        if (st != KvBridgeStatus::Ok) return st;
        records.push_back(br.record);
    }
    out = std::move(records);
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

KvBridgeStatus kv_bridge_bound_records_digest(
        const std::vector<KvBridgeBoundRecord> & bound,
        std::string & sha256_out,
        std::string * reason) {
    sha256_out.clear();
    if (bound.empty()) {
        return fail(reason, KvBridgeStatus::NoDataInsufficient);
    }
    for (const KvBridgeBoundRecord & br : bound) {
        const KvBridgeStatus st = validate_bound_record(br, reason);
        if (st != KvBridgeStatus::Ok) return st;
    }
    const std::string j = bound_records_canonical_json(bound);
    if (j.empty()) return fail(reason, KvBridgeStatus::NoDataInvalidRecord);
    sha256_out = kvfeat::kv_feat_sha256_hex(j);
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

KvBridgeStatus kv_bridge_model_provenance(
        const std::vector<KvBridgeBoundRecord> & bound,
        const kvpolicy::KvPolicyClassifier & classifier,
        KvBridgeModelProvenance & out,
        std::string * reason) {
    out = KvBridgeModelProvenance{};
    if (!classifier.valid()) {
        out.status = KvBridgeStatus::RedInvalidModel;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    if (bound.empty()) {
        out.status = KvBridgeStatus::NoDataInsufficient;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    const std::string source_label = bound.front().source_label;
    if (!label_valid(source_label)) {
        out.status = KvBridgeStatus::RedInvalidProvenance;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    std::set<std::string> unique_features;
    for (const KvBridgeBoundRecord & br : bound) {
        const KvBridgeStatus st = validate_bound_record(br, reason);
        if (st != KvBridgeStatus::Ok) {
            out.status = st;
            out.reason = st == KvBridgeStatus::RedInvalidProvenance
                                 ? kv_bridge_status_reason(st)
                                 : (reason != nullptr && !reason->empty()
                                            ? *reason
                                            : kv_bridge_status_reason(st));
            return st;
        }
        if (br.source_label != source_label) {
            out.status = KvBridgeStatus::RedInvalidProvenance;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = out.reason;
            return out.status;
        }
        unique_features.insert(br.feature_sha256);
    }
    std::string records_sha;
    const KvBridgeStatus rst =
            kv_bridge_bound_records_digest(bound, records_sha, reason);
    if (rst != KvBridgeStatus::Ok) {
        out.status = rst;
        out.reason = kv_bridge_status_reason(rst);
        return rst;
    }
    const std::string model_sha = classifier.model_sha256();
    if (!hex_lower_exact(model_sha, 64) ||
        model_sha != kvpolicy::kv_policy_model_sha256(classifier.model())) {
        out.status = KvBridgeStatus::RedInvalidModel;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    std::ostringstream fj;
    fj.imbue(std::locale::classic());
    fj << "{\"schema\":\"kvbridge-feature-set-v1\",\"feature_sha256\":[";
    bool first = true;
    for (const std::string & h : unique_features) {
        if (!first) fj << ",";
        first = false;
        fj << "\"" << h << "\"";
    }
    fj << "]}";
    const std::string features_json = fj.str();
    const std::string features_sha =
            kvfeat::kv_feat_sha256_hex(features_json);

    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"schema\":\"kvbridge-model-provenance-v1\""
        << ",\"schema_version\":" << kKvBridgeModelProvenanceSchemaVersion
        << ",\"execution_class\":\"" << kv_bridge_execution_class() << "\""
        << ",\"source_label\":\"" << source_label << "\""
        << ",\"features_sha256\":\"" << features_sha << "\""
        << ",\"records_sha256\":\"" << records_sha << "\""
        << ",\"model_sha256\":\"" << model_sha << "\""
        << "}";
    if (!oss.good()) {
        out.status = KvBridgeStatus::RedMalformedEnvelope;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    out.status = KvBridgeStatus::Ok;
    out.reason = "OK";
    out.source_label = source_label;
    out.features_sha256 = features_sha;
    out.records_sha256 = records_sha;
    out.model_sha256 = model_sha;
    out.canonical_json = oss.str();
    out.sha256 = kvfeat::kv_feat_sha256_hex(out.canonical_json);
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

KvBridgeStatus kv_bridge_verify_model_provenance(
        const KvBridgeModelProvenance & provenance,
        std::string * reason) {
    if (provenance.status != KvBridgeStatus::Ok) {
        if (reason != nullptr) {
            *reason = provenance.reason.empty()
                              ? kv_bridge_status_reason(provenance.status)
                              : provenance.reason;
        }
        return provenance.status;
    }
    if (!label_valid(provenance.source_label) ||
        !hex_lower_exact(provenance.features_sha256, 64) ||
        !hex_lower_exact(provenance.records_sha256, 64) ||
        !hex_lower_exact(provenance.model_sha256, 64) ||
        provenance.canonical_json.empty() ||
        !hex_lower_exact(provenance.sha256, 64)) {
        return fail(reason, KvBridgeStatus::RedMalformedEnvelope);
    }
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"schema\":\"kvbridge-model-provenance-v1\""
        << ",\"schema_version\":" << kKvBridgeModelProvenanceSchemaVersion
        << ",\"execution_class\":\"" << kv_bridge_execution_class() << "\""
        << ",\"source_label\":\"" << provenance.source_label << "\""
        << ",\"features_sha256\":\"" << provenance.features_sha256 << "\""
        << ",\"records_sha256\":\"" << provenance.records_sha256 << "\""
        << ",\"model_sha256\":\"" << provenance.model_sha256 << "\""
        << "}";
    const std::string expected = oss.str();
    if (provenance.canonical_json != expected) {
        return fail(reason, KvBridgeStatus::RedTamperedReceipt);
    }
    if (kvfeat::kv_feat_sha256_hex(expected) != provenance.sha256) {
        return fail(reason, KvBridgeStatus::RedShaMismatch);
    }
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Combined bridge receipt
// -----------------------------------------------------------------------------

namespace {

MappingFailure build_receipt_json(const KvBridgeReceiptInputs & in,
                                  std::string & out_json) {
    MappingFailure m;
    out_json.clear();
    if (!label_valid(in.source_label)) {
        m.status = KvBridgeStatus::NoDataInvalidConfig;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    if (in.feature_sha256.empty()) {
        m.status = KvBridgeStatus::NoDataMissing;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    if (in.policy_features_sha256.empty() &&
        in.geometry_signature_sha256.empty()) {
        m.status = KvBridgeStatus::NoDataMissing;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    const std::string * required[] = {
        &in.feature_sha256, &in.policy_features_sha256,
        &in.policy_records_sha256, &in.policy_model_sha256,
        &in.policy_decision_sha256, &in.geometry_signature_sha256,
        &in.geometry_plan_digest, &in.geometry_receipt_digest,
    };
    for (const std::string * h : required) {
        if (!h->empty() && !hex_lower_exact(*h, 64)) {
            m.status = KvBridgeStatus::RedMalformedEnvelope;
            m.reason = kv_bridge_status_reason(m.status);
            return m;
        }
    }
    if (in.geometry_plan_digest.empty() != in.geometry_receipt_digest.empty()) {
        m.status = KvBridgeStatus::RedMalformedEnvelope;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    const std::string scope = in.source_label == "SYNTHETIC"
            ? "SYNTHETIC-BRIDGE"
            : "CAPTURED-BRIDGE";
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"schema\":\"kvbridge.v1\""
        << ",\"schema_version\":" << kKvBridgeSchemaVersion
        << ",\"execution_class\":\"" << kv_bridge_execution_class() << "\""
        << ",\"scope\":\"" << scope << "\""
        << ",\"source_label\":\"" << in.source_label << "\""
        << ",\"feature_sha256\":\"" << in.feature_sha256 << "\""
        << ",\"policy_features_sha256\":\"" << in.policy_features_sha256 << "\""
        << ",\"policy_records_sha256\":\"" << in.policy_records_sha256 << "\""
        << ",\"policy_model_sha256\":\"" << in.policy_model_sha256 << "\""
        << ",\"policy_decision_sha256\":\"" << in.policy_decision_sha256 << "\""
        << ",\"geometry_signature_sha256\":\"" << in.geometry_signature_sha256 << "\""
        << ",\"geometry_plan_digest\":\"" << in.geometry_plan_digest << "\""
        << ",\"geometry_receipt_digest\":\"" << in.geometry_receipt_digest << "\""
        << "}";
    if (!oss.good()) {
        m.status = KvBridgeStatus::RedMalformedEnvelope;
        m.reason = kv_bridge_status_reason(m.status);
        return m;
    }
    out_json = oss.str();
    m.status = KvBridgeStatus::Ok;
    m.reason = "OK";
    return m;
}

} // namespace

KvBridgeStatus kv_bridge_make_receipt(
        const KvBridgeReceiptInputs & inputs,
        KvBridgeReceipt & out,
        std::string * reason) {
    out = KvBridgeReceipt{};
    std::string json;
    MappingFailure mf = build_receipt_json(inputs, json);
    if (mf.status != KvBridgeStatus::Ok) {
        out.status = mf.status;
        out.reason = mf.reason;
        if (reason != nullptr) *reason = mf.reason;
        return mf.status;
    }
    out.status = KvBridgeStatus::Ok;
    out.reason = "OK";
    out.inputs = inputs;
    out.canonical_json = json;
    out.sha256 = kvfeat::kv_feat_sha256_hex(json);
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

KvBridgeStatus kv_bridge_verify_receipt(
        const KvBridgeReceipt & receipt,
        std::string * reason) {
    if (receipt.status != KvBridgeStatus::Ok) {
        if (reason != nullptr) {
            *reason = receipt.reason.empty()
                              ? kv_bridge_status_reason(receipt.status)
                              : receipt.reason;
        }
        return receipt.status;
    }
    if (receipt.canonical_json.empty() ||
        !hex_lower_exact(receipt.sha256, 64)) {
        return fail(reason, KvBridgeStatus::RedMalformedEnvelope);
    }
    std::string expected;
    MappingFailure mf = build_receipt_json(receipt.inputs, expected);
    if (mf.status != KvBridgeStatus::Ok) {
        return fail(reason, mf.status);
    }
    if (receipt.canonical_json != expected) {
        return fail(reason, KvBridgeStatus::RedTamperedReceipt);
    }
    if (kvfeat::kv_feat_sha256_hex(expected) != receipt.sha256) {
        return fail(reason, KvBridgeStatus::RedShaMismatch);
    }
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Geometry mapping and planner adapter
// -----------------------------------------------------------------------------

bool kv_bridge_geometry_constraints_valid(
        const KvBridgeGeometryConstraints & c,
        std::string * reason) noexcept {
    if (c.min_bits == 0 || c.max_bits > 64 || c.min_bits > c.max_bits) {
        if (reason != nullptr) *reason = "NODATA:invalid-config";
        return false;
    }
    if (c.allow_rank &&
        (c.rank_min == 0 || c.rank_max < c.rank_min || c.rank_step == 0)) {
        if (reason != nullptr) *reason = "NODATA:invalid-config";
        return false;
    }
    if (c.allow_tensor &&
        (c.tensor_min == 0 || c.tensor_max < c.tensor_min ||
         c.tensor_step == 0)) {
        if (reason != nullptr) *reason = "NODATA:invalid-config";
        return false;
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

namespace {

kvgeom::KvGeomStream geom_stream(kvfeat::KvFeatStream s) noexcept {
    return s == kvfeat::KvFeatStream::Key ? kvgeom::KvGeomStream::Key
                                          : kvgeom::KvGeomStream::Value;
}

KvBridgeStatus make_geometry_constraints(
        const KvBridgeGeometryConstraints & c,
        uint64_t rows, uint64_t cols, uint8_t raw_element_bytes,
        kvgeom::KvGeomUnitConstraints & out,
        std::string * reason) {
    std::string cr;
    if (!kv_bridge_geometry_constraints_valid(c, &cr)) {
        if (reason != nullptr) *reason = cr;
        return KvBridgeStatus::NoDataInvalidConfig;
    }
    uint64_t width = 0;
    if (!add_u64(rows, cols, width) ||
        !mul_u64(width, raw_element_bytes, width) || width == 0) {
        return fail(reason, KvBridgeStatus::RedOverflow);
    }
    out = kvgeom::KvGeomUnitConstraints{};
    out.min_bits = c.min_bits;
    out.max_bits = c.max_bits;
    out.allow_rank = c.allow_rank;
    out.rank_min = c.rank_min;
    out.rank_max = c.rank_max;
    out.rank_step = c.rank_step;
    out.rank_unit_bytes = c.allow_rank ? width : 0;
    out.allow_tensor = c.allow_tensor;
    out.tensor_min = c.tensor_min;
    out.tensor_max = c.tensor_max;
    out.tensor_step = c.tensor_step;
    out.tensor_unit_bytes = c.allow_tensor ? width : 0;
    out.allow_lossless = c.allow_lossless;
    out.pinned = false;
    out.require_lossless = false;
    out.min_bytes = 0;
    out.max_bytes = 0;
    return KvBridgeStatus::Ok;
}

KvBridgeStatus geometry_mapping_canonical(
        const KvBridgeGeometryMapping & mapping,
        std::string & out_json,
        std::string & out_sha) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"schema\":\"kvbridge-geometry-v1\""
        << ",\"source_label\":\"" << mapping.source_label << "\""
        << ",\"feature_sha256\":\"" << mapping.feature_sha256 << "\""
        << ",\"blocks\":[";
    for (size_t i = 0; i < mapping.blocks.size(); ++i) {
        const KvBridgeGeometryBlock & b = mapping.blocks[i];
        if (i) oss << ",";
        oss << "{\"id\":\"" << kvgeom::kv_geom_unit_id_string(b.id)
            << "\",\"elements\":" << b.elements
            << ",\"spectral_dim\":" << b.spectral_dim
            << ",\"spectral_approximate\":"
            << (b.spectral_approximate ? "true" : "false")
            << ",\"attention_available\":"
            << (b.attention_available ? "true" : "false")
            << ",\"principal_overlap_source\":\""
            << json_escape(b.principal_overlap_source) << "\""
            << ",\"eigenvalues\":[";
        for (size_t k = 0; k < b.signature.covariance_eigenvalues.size(); ++k) {
            if (k) oss << ",";
            oss << fmt_double(b.signature.covariance_eigenvalues[k]);
        }
        oss << "],\"principal_angles\":[";
        for (size_t k = 0; k < b.signature.principal_angles.size(); ++k) {
            if (k) oss << ",";
            oss << fmt_double(b.signature.principal_angles[k]);
        }
        oss << "],\"holonomy\":" << fmt_double(b.signature.holonomy)
            << ",\"attention_sensitivity\":"
            << fmt_double(b.signature.attention_sensitivity)
            << ",\"effective_rank\":" << fmt_double(b.metrics.effective_rank)
            << ",\"participation_ratio\":"
            << fmt_double(b.metrics.participation_ratio)
            << ",\"principal_overlap\":"
            << fmt_double(b.metrics.principal_overlap)
            << ",\"importance\":" << fmt_double(b.importance)
            << "}";
    }
    oss << "]}";
    if (!oss.good()) return KvBridgeStatus::RedMalformedEnvelope;
    out_json = oss.str();
    out_sha = kvfeat::kv_feat_sha256_hex(out_json);
    return KvBridgeStatus::Ok;
}

} // namespace

KvBridgeStatus kv_bridge_geometry_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        KvBridgeGeometryMapping & out,
        std::string * reason) {
    out = KvBridgeGeometryMapping{};
    if (!kv_bridge_config_valid(config, reason)) {
        out.status = KvBridgeStatus::NoDataInvalidConfig;
        out.reason = kv_bridge_status_reason(out.status);
        return out.status;
    }
    {
        std::string cr;
        if (!kv_bridge_geometry_constraints_valid(constraints, &cr)) {
            out.status = KvBridgeStatus::NoDataInvalidConfig;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = cr;
            return out.status;
        }
    }
    MappingFailure vf = check_feature_result(result);
    if (vf.status != KvBridgeStatus::Ok) {
        out.status = vf.status;
        out.reason = vf.reason;
        if (reason != nullptr) *reason = vf.reason;
        return vf.status;
    }
    const kvgeom::KvGeomImportanceWeights weights{};
    std::set<std::string> seen_ids;
    for (const kvfeat::KvFeatBlockFeatures & blk : result.blocks) {
        KvBridgeGeometryBlock gb;
        gb.id.layer = blk.layer;
        gb.id.head = 0u;
        gb.id.stream = geom_stream(blk.stream);
        const std::string id_str = kvgeom::kv_geom_unit_id_string(gb.id);
        if (!seen_ids.insert(id_str).second) {
            out.status = KvBridgeStatus::NoDataShape;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = out.reason;
            return out.status;
        }
        if (blk.normalized_eigenvalues.empty()) {
            out.status = KvBridgeStatus::NoDataMissingGeometry;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = out.reason;
            return out.status;
        }
        gb.signature.covariance_eigenvalues = blk.normalized_eigenvalues;
        gb.spectral_dim =
                static_cast<uint32_t>(blk.normalized_eigenvalues.size());
        gb.spectral_approximate = blk.spectral_approximate;
        if (result.attention_available && blk.attention_present) {
            gb.signature.attention_sensitivity = blk.attention_sensitivity;
            gb.attention_available = true;
        } else if (config.allow_absent_geometry_attention) {
            gb.signature.attention_sensitivity = 0.0;
            gb.attention_available = false;
        } else {
            out.status = KvBridgeStatus::NoDataMissingAttention;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = out.reason;
            return out.status;
        }

        bool have_overlap = false;
        double overlap = 0.0;
        if (result.kv_cross_available) {
            overlap = result.feature_vector[
                    kvfeat::kv_feat_dim_index(kvfeat::KvFeatDim::KvPrincipalOverlap)];
            gb.principal_overlap_source = "kv-principal-overlap";
            have_overlap = true;
        } else if (blk.head_sharing_available) {
            overlap = blk.head_sharing;
            gb.principal_overlap_source = "head-sharing-proxy";
            have_overlap = true;
        } else if (result.head_sharing_available) {
            overlap = result.feature_vector[
                    kvfeat::kv_feat_dim_index(kvfeat::KvFeatDim::HeadSharing)];
            gb.principal_overlap_source = "head-sharing-proxy";
            have_overlap = true;
        } else if (result.layer_sharing_available) {
            overlap = result.feature_vector[
                    kvfeat::kv_feat_dim_index(kvfeat::KvFeatDim::LayerSharing)];
            gb.principal_overlap_source = "layer-sharing-proxy";
            have_overlap = true;
        } else if (config.allow_absent_geometry_overlap) {
            gb.principal_overlap_source = "none";
            have_overlap = false;
        } else {
            out.status = KvBridgeStatus::NoDataMissingOverlap;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = out.reason;
            return out.status;
        }
        if (have_overlap) {
            if (!finite_num(overlap)) {
                out.status = KvBridgeStatus::NoDataNonFinite;
                out.reason = kv_bridge_status_reason(out.status);
                if (reason != nullptr) *reason = out.reason;
                return out.status;
            }
            if (overlap < 0.0 || overlap > 1.0) {
                out.status = KvBridgeStatus::NoDataInvalidFeature;
                out.reason = kv_bridge_status_reason(out.status);
                if (reason != nullptr) *reason = out.reason;
                return out.status;
            }
            const double angle =
                    std::acos(std::sqrt(clamp01(overlap)));
            if (!finite_num(angle)) {
                out.status = KvBridgeStatus::RedOverflow;
                out.reason = kv_bridge_status_reason(out.status);
                if (reason != nullptr) *reason = out.reason;
                return out.status;
            }
            gb.signature.principal_angles = {angle};
        }
        gb.signature.holonomy = 0.0;

        const char * gr = nullptr;
        if (!kvgeom::kv_geom_signature_valid(gb.signature, &gr) ||
            !kvgeom::kv_geom_derive_metrics(gb.signature, gb.metrics, &gr)) {
            const std::string sgr = gr != nullptr ? gr : "NODATA:invalid-input";
            out.status = (sgr.find("non-finite") != std::string::npos)
                                 ? KvBridgeStatus::NoDataNonFinite
                                 : (sgr.find("missing-geometry") != std::string::npos
                                            ? KvBridgeStatus::NoDataMissingGeometry
                                            : KvBridgeStatus::NoDataInvalidFeature);
            out.reason = sgr;
            if (reason != nullptr) *reason = sgr;
            return out.status;
        }
        gb.importance = kvgeom::kv_geom_importance(gb.metrics, weights);
        if (!finite_num(gb.importance) || gb.importance < 0.0 ||
            gb.importance > 1.0) {
            out.status = KvBridgeStatus::RedOverflow;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = out.reason;
            return out.status;
        }
        uint64_t elems = 0;
        if (!mul_u64(blk.rows, blk.cols, elems) || elems == 0) {
            out.status = KvBridgeStatus::RedOverflow;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = out.reason;
            return out.status;
        }
        gb.elements = elems;

        kvgeom::KvGeomUnit unit;
        unit.id = gb.id;
        unit.present = true;
        unit.elements = elems;
        unit.overhead_bytes = constraints.overhead_bytes;
        unit.geometry = gb.signature;
        const KvBridgeStatus cst = make_geometry_constraints(
                constraints, blk.rows, blk.cols, config.raw_element_bytes,
                unit.constraints, reason);
        if (cst != KvBridgeStatus::Ok) {
            out.status = cst;
            out.reason = cst == KvBridgeStatus::RedOverflow
                                 ? kv_bridge_status_reason(cst)
                                 : (reason != nullptr && !reason->empty()
                                            ? *reason
                                            : kv_bridge_status_reason(cst));
            return cst;
        }
        unit.attention_critical = constraints.attention_critical;
        out.blocks.push_back(gb);
        out.units.push_back(unit);
    }
    out.source_label = result.source_label;
    out.feature_sha256 = result.sha256;
    const KvBridgeStatus cst = geometry_mapping_canonical(
            out, out.canonical_json, out.signature_sha256);
    if (cst != KvBridgeStatus::Ok) {
        out.status = cst;
        out.reason = kv_bridge_status_reason(cst);
        if (reason != nullptr) *reason = out.reason;
        return cst;
    }
    out.status = KvBridgeStatus::Ok;
    out.reason = "OK";
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

KvBridgeStatus kv_bridge_naive_geometry_units_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        std::vector<kvgeom::KvGeomUnit> & out,
        std::string * reason) {
    out.clear();
    if (!kv_bridge_config_valid(config, reason)) {
        return KvBridgeStatus::NoDataInvalidConfig;
    }
    {
        std::string cr;
        if (!kv_bridge_geometry_constraints_valid(constraints, &cr)) {
            if (reason != nullptr) *reason = cr;
            return KvBridgeStatus::NoDataInvalidConfig;
        }
    }
    MappingFailure vf = check_feature_result(result);
    if (vf.status != KvBridgeStatus::Ok) {
        if (reason != nullptr) *reason = vf.reason;
        return vf.status;
    }
    std::set<std::string> seen_ids;
    std::vector<kvgeom::KvGeomUnit> units;
    for (const kvfeat::KvFeatBlockFeatures & blk : result.blocks) {
        kvgeom::KvGeomUnit unit;
        unit.id.layer = blk.layer;
        unit.id.head = 0u;
        unit.id.stream = geom_stream(blk.stream);
        const std::string id_str = kvgeom::kv_geom_unit_id_string(unit.id);
        if (!seen_ids.insert(id_str).second) {
            return fail(reason, KvBridgeStatus::NoDataShape);
        }
        size_t m = blk.normalized_eigenvalues.size();
        if (m == 0) {
            if (blk.rows > 1 && blk.cols > 0) {
                m = std::min<size_t>(static_cast<size_t>(blk.rows - 1u),
                                     static_cast<size_t>(blk.cols));
            }
        }
        if (m == 0 || m > 65536u) {
            return fail(reason, KvBridgeStatus::NoDataMissingGeometry);
        }
        const double p = 1.0 / static_cast<double>(m);
        unit.geometry.covariance_eigenvalues.assign(m, p);
        unit.geometry.holonomy = 0.0;
        unit.geometry.attention_sensitivity = 0.0;
        const char * gr = nullptr;
        if (!kvgeom::kv_geom_signature_valid(unit.geometry, &gr)) {
            if (reason != nullptr) {
                *reason = gr != nullptr ? gr : "NODATA:invalid-input";
            }
            return KvBridgeStatus::NoDataInvalidFeature;
        }
        uint64_t elems = 0;
        if (!mul_u64(blk.rows, blk.cols, elems) || elems == 0) {
            return fail(reason, KvBridgeStatus::RedOverflow);
        }
        unit.elements = elems;
        unit.present = true;
        unit.overhead_bytes = constraints.overhead_bytes;
        const KvBridgeStatus cst = make_geometry_constraints(
                constraints, blk.rows, blk.cols, config.raw_element_bytes,
                unit.constraints, reason);
        if (cst != KvBridgeStatus::Ok) return cst;
        unit.attention_critical = constraints.attention_critical;
        units.push_back(std::move(unit));
    }
    out = std::move(units);
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

KvBridgeStatus kv_bridge_plan_geometry_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        const kvgeom::KvGeomPlannerConfig & planner_config,
        KvBridgeGeometryPlanResult & out,
        std::string * reason) {
    out = KvBridgeGeometryPlanResult{};
    if (!kv_bridge_config_valid(config, reason)) {
        out.status = KvBridgeStatus::NoDataInvalidConfig;
        out.reason = kv_bridge_status_reason(out.status);
        return out.status;
    }
    const char * pr = nullptr;
    if (!kvgeom::kv_geom_config_valid(planner_config, &pr)) {
        const std::string reason_tag = pr != nullptr ? pr : "NODATA:invalid-input";
        out.status = (reason_tag.rfind("RED:", 0) == 0)
                             ? (reason_tag == "RED:constraint-conflict"
                                        ? KvBridgeStatus::RedConstraintConflict
                                        : KvBridgeStatus::NoDataInvalidConfig)
                             : KvBridgeStatus::NoDataInvalidConfig;
        out.reason = reason_tag;
        if (reason != nullptr) *reason = reason_tag;
        return out.status;
    }
    if (planner_config.raw_bits_per_element !=
        static_cast<uint32_t>(config.raw_element_bytes) * 8u) {
        out.status = KvBridgeStatus::NoDataShape;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    KvBridgeGeometryMapping mapping;
    const KvBridgeStatus mst = kv_bridge_geometry_from_result(
            result, config, constraints, mapping, reason);
    if (mst != KvBridgeStatus::Ok) {
        out.status = mst;
        out.reason = mapping.reason.empty()
                             ? kv_bridge_status_reason(mst)
                             : mapping.reason;
        return mst;
    }
    out.feature_sha256 = mapping.feature_sha256;
    out.geometry_signature_sha256 = mapping.signature_sha256;
    out.blocks = mapping.blocks;
    out.units = mapping.units;

    kvgeom::KvGeomControlSuite suite =
            kvgeom::kv_geom_plan_with_controls(mapping.units, planner_config);
    out.geometry = suite.geometry;
    out.uniform = suite.uniform;
    out.static_control = suite.static_control;
    out.blind = suite.blind;
    out.comparison = suite.comparison;

    const auto check_plan = [&](const kvgeom::KvGeomPlan & p,
                                const char * tag) -> MappingFailure {
        MappingFailure m;
        if (p.status != kvgeom::KvGeomStatus::Ok) {
            m = map_geom_status(p.status);
            if (p.reason != nullptr && p.reason[0] != '\0') {
                m.reason = p.reason;
            }
            return m;
        }
        if (kvgeom::kv_geom_integrity_status(p) != kvgeom::KvGeomStatus::Ok) {
            m.status = KvBridgeStatus::RedTamperedReceipt;
            m.reason = kv_bridge_status_reason(m.status);
            return m;
        }
        (void)tag;
        m.status = KvBridgeStatus::Ok;
        m.reason = "OK";
        return m;
    };
    MappingFailure gm = check_plan(out.geometry, "geometry");
    if (gm.status == KvBridgeStatus::Ok) {
        gm = check_plan(out.uniform, "uniform");
    }
    if (gm.status == KvBridgeStatus::Ok) {
        gm = check_plan(out.static_control, "static");
    }
    if (gm.status == KvBridgeStatus::Ok) {
        gm = check_plan(out.blind, "blind");
    }
    if (gm.status != KvBridgeStatus::Ok) {
        out.status = gm.status;
        out.reason = gm.reason;
        if (reason != nullptr) *reason = gm.reason;
        return gm.status;
    }
    out.geometry_integrity_ok = true;
    out.uniform_integrity_ok = true;
    out.static_integrity_ok = true;
    out.blind_integrity_ok = true;
    out.status = KvBridgeStatus::Ok;
    out.reason = "OK";
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Matched controls
// -----------------------------------------------------------------------------

const char * kv_bridge_control_route_name(KvBridgeControlRoute route) noexcept {
    switch (route) {
        case KvBridgeControlRoute::Unknown: return "unknown";
        case KvBridgeControlRoute::SpectralLowRank: return "spectral-low-rank";
        case KvBridgeControlRoute::HeadSharing: return "head-sharing";
        case KvBridgeControlRoute::OutlierFeedback: return "outlier-feedback";
        case KvBridgeControlRoute::AttentionSensitive: return "attention-sensitive";
        case KvBridgeControlRoute::QuantHigh: return "quant-high";
        case KvBridgeControlRoute::QuantMid: return "quant-mid";
    }
    return "unknown";
}

KvBridgeControlRoute kv_bridge_control_route(
        const kvpolicy::KvPolicyFeatures & features) noexcept {
    if (!kvpolicy::kv_policy_features_valid(features, nullptr)) {
        return KvBridgeControlRoute::Unknown;
    }
    if (features.outlier_ratio >= 0.05) {
        return KvBridgeControlRoute::OutlierFeedback;
    }
    if (features.attention_sensitivity >= 0.55) {
        return KvBridgeControlRoute::AttentionSensitive;
    }
    if (features.effective_rank < 0.30 &&
        features.energy_concentration > 0.55) {
        return KvBridgeControlRoute::SpectralLowRank;
    }
    if (features.head_sharing >= 0.85) {
        return KvBridgeControlRoute::HeadSharing;
    }
    if (features.entropy >= 0.80) {
        return KvBridgeControlRoute::QuantHigh;
    }
    return KvBridgeControlRoute::QuantMid;
}

namespace {

KvBridgeStatus geometry_control_for_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        const kvgeom::KvGeomPlannerConfig & planner_config,
        bool naive,
        kvgeom::KvGeomControlSuite & suite,
        std::string * reason) {
    if (naive) {
        std::vector<kvgeom::KvGeomUnit> units;
        const KvBridgeStatus ust = kv_bridge_naive_geometry_units_from_result(
                result, config, constraints, units, reason);
        if (ust != KvBridgeStatus::Ok) return ust;
        suite = kvgeom::kv_geom_plan_with_controls(units, planner_config);
    } else {
        KvBridgeGeometryPlanResult plan_res;
        const KvBridgeStatus pst = kv_bridge_plan_geometry_from_result(
                result, config, constraints, planner_config, plan_res, reason);
        if (pst != KvBridgeStatus::Ok) return pst;
        suite.geometry = plan_res.geometry;
        suite.uniform = plan_res.uniform;
        suite.static_control = plan_res.static_control;
        suite.blind = plan_res.blind;
        suite.comparison = plan_res.comparison;
    }
    const kvgeom::KvGeomPlan * plans[4] = {
        &suite.geometry, &suite.uniform, &suite.static_control, &suite.blind,
    };
    for (const kvgeom::KvGeomPlan * p : plans) {
        if (p->status != kvgeom::KvGeomStatus::Ok) {
            const MappingFailure mf = map_geom_status(p->status);
            if (reason != nullptr) {
                *reason = p->reason != nullptr
                                  ? p->reason
                                  : kv_bridge_status_reason(mf.status);
            }
            return mf.status;
        }
        if (kvgeom::kv_geom_integrity_status(*p) != kvgeom::KvGeomStatus::Ok) {
            return fail(reason, KvBridgeStatus::RedTamperedReceipt);
        }
    }
    return KvBridgeStatus::Ok;
}

} // namespace

KvBridgeStatus kv_bridge_evaluate_controls(
        const std::vector<KvBridgeControlFixture> & routing_fixtures,
        const kvfeat::KvFeatResult & structured_geometry_capture,
        const kvfeat::KvFeatResult & isotropic_capture,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        const kvgeom::KvGeomPlannerConfig & planner_config,
        KvBridgeControlReport & out,
        std::string * reason) {
    out = KvBridgeControlReport{};
    if (!kv_bridge_config_valid(config, reason)) {
        out.status = KvBridgeStatus::NoDataInvalidConfig;
        out.reason = kv_bridge_status_reason(out.status);
        return out.status;
    }
    {
        std::string cr;
        if (!kv_bridge_geometry_constraints_valid(constraints, &cr)) {
            out.status = KvBridgeStatus::NoDataInvalidConfig;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = cr;
            return out.status;
        }
    }
    const char * pr = nullptr;
    if (!kvgeom::kv_geom_config_valid(planner_config, &pr)) {
        out.status = KvBridgeStatus::NoDataInvalidConfig;
        out.reason = pr != nullptr ? pr : "NODATA:invalid-config";
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    if (planner_config.raw_bits_per_element !=
        static_cast<uint32_t>(config.raw_element_bytes) * 8u) {
        out.status = KvBridgeStatus::NoDataShape;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }
    if (routing_fixtures.empty()) {
        out.status = KvBridgeStatus::NoDataInsufficient;
        out.reason = kv_bridge_status_reason(out.status);
        if (reason != nullptr) *reason = out.reason;
        return out.status;
    }

    for (const KvBridgeControlFixture & fx : routing_fixtures) {
        if (fx.expected_route == KvBridgeControlRoute::Unknown) {
            out.status = KvBridgeStatus::NoDataInvalidConfig;
            out.reason = kv_bridge_status_reason(out.status);
            if (reason != nullptr) *reason = out.reason;
            return out.status;
        }
        ++out.structured_cases;
        KvPolicyFeatureMapping fm;
        KvBridgeStatus st = kv_bridge_policy_features_from_result(
                fx.result, config, fm, reason);
        if (st != KvBridgeStatus::Ok) {
            out.status = st;
            out.reason = fm.reason.empty()
                                 ? kv_bridge_status_reason(st)
                                 : fm.reason;
            return st;
        }
        KvPolicyFeatureMapping nm;
        st = kv_bridge_naive_policy_features_from_result(
                fx.result, config, nm, reason);
        if (st != KvBridgeStatus::Ok) {
            out.status = st;
            out.reason = nm.reason.empty()
                                 ? kv_bridge_status_reason(st)
                                 : nm.reason;
            return st;
        }
        if (kv_bridge_control_route(fm.features) == fx.expected_route) {
            ++out.feature_routed_correct;
        }
        if (kv_bridge_control_route(nm.features) == fx.expected_route) {
            ++out.naive_routed_correct;
        }
    }
    out.feature_beats_naive_routing =
            out.feature_routed_correct > out.naive_routed_correct;

    kvgeom::KvGeomControlSuite feature_structured;
    kvgeom::KvGeomControlSuite naive_structured;
    KvBridgeStatus st = geometry_control_for_result(
            structured_geometry_capture, config, constraints, planner_config,
            false, feature_structured, reason);
    if (st != KvBridgeStatus::Ok) {
        out.status = st;
        out.reason = reason != nullptr && !reason->empty()
                             ? *reason
                             : kv_bridge_status_reason(st);
        return st;
    }
    st = geometry_control_for_result(
            structured_geometry_capture, config, constraints, planner_config,
            true, naive_structured, reason);
    if (st != KvBridgeStatus::Ok) {
        out.status = st;
        out.reason = reason != nullptr && !reason->empty()
                             ? *reason
                             : kv_bridge_status_reason(st);
        return st;
    }
    out.feature_geometry_informative =
            feature_structured.geometry.geometry_informative;
    out.naive_geometry_informative =
            naive_structured.geometry.geometry_informative;
    out.feature_geometry_beats_uniform =
            feature_structured.comparison.comparable &&
            feature_structured.comparison.geometry_beats_uniform;
    out.naive_geometry_beats_uniform =
            naive_structured.comparison.comparable &&
            naive_structured.comparison.geometry_beats_uniform;
    out.feature_beats_naive_geometry =
            out.feature_geometry_informative &&
            out.feature_geometry_beats_uniform &&
            !out.naive_geometry_informative &&
            !out.naive_geometry_beats_uniform;

    kvgeom::KvGeomControlSuite feature_iso;
    kvgeom::KvGeomControlSuite naive_iso;
    st = geometry_control_for_result(
            isotropic_capture, config, constraints, planner_config,
            false, feature_iso, reason);
    if (st != KvBridgeStatus::Ok) {
        out.status = st;
        out.reason = reason != nullptr && !reason->empty()
                             ? *reason
                             : kv_bridge_status_reason(st);
        return st;
    }
    st = geometry_control_for_result(
            isotropic_capture, config, constraints, planner_config,
            true, naive_iso, reason);
    if (st != KvBridgeStatus::Ok) {
        out.status = st;
        out.reason = reason != nullptr && !reason->empty()
                             ? *reason
                             : kv_bridge_status_reason(st);
        return st;
    }
    out.isotropic_feature_informative =
            feature_iso.geometry.geometry_informative;
    out.isotropic_naive_informative =
            naive_iso.geometry.geometry_informative;
    out.isotropic_feature_beats_uniform =
            feature_iso.comparison.comparable &&
            feature_iso.comparison.geometry_beats_uniform;
    out.isotropic_naive_beats_uniform =
            naive_iso.comparison.comparable &&
            naive_iso.comparison.geometry_beats_uniform;
    out.isotropic_no_win =
            !out.isotropic_feature_informative &&
            !out.isotropic_naive_informative &&
            !out.isotropic_feature_beats_uniform &&
            !out.isotropic_naive_beats_uniform;

    out.status = KvBridgeStatus::Ok;
    out.reason = "OK";
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Tuner adapter
// -----------------------------------------------------------------------------

KvBridgeStatus kv_bridge_action_to_tuner_config(
        kvpolicy::KvPolicyActionId action,
        uint32_t spectral_components,
        uint32_t tensor_rank,
        kvtune::KvCompressionConfig & out,
        std::string * reason) {
    out = kvtune::KvCompressionConfig{};
    if (!kvpolicy::kv_policy_action_valid(action)) {
        return fail(reason, KvBridgeStatus::NoDataUnsupportedAction);
    }
    switch (action) {
        case kvpolicy::KvPolicyActionId::Lossless:
            out.kind = kvtune::KvCompressionKind::Lossless;
            break;
        case kvpolicy::KvPolicyActionId::Quant2:
        case kvpolicy::KvPolicyActionId::Quant3:
        case kvpolicy::KvPolicyActionId::Quant4:
        case kvpolicy::KvPolicyActionId::Quant6:
        case kvpolicy::KvPolicyActionId::Quant8:
            out.kind = kvtune::KvCompressionKind::NaiveQuant;
            out.quant_bits = kvpolicy::kv_policy_action_quant_bits(action);
            break;
        case kvpolicy::KvPolicyActionId::SpectralLowRank: {
            out.kind = kvtune::KvCompressionKind::Spectral;
            uint32_t comp = spectral_components;
            if (comp == 0) {
                comp = static_cast<uint32_t>(
                        kvpolicy::kv_policy_action_rank(action));
            }
            if (comp == 0) comp = 1;
            out.spectral_components = comp;
            break;
        }
        case kvpolicy::KvPolicyActionId::TensorTrain: {
            out.kind = kvtune::KvCompressionKind::Tensor;
            uint32_t rank = tensor_rank;
            if (rank == 0) {
                rank = static_cast<uint32_t>(
                        kvpolicy::kv_policy_action_rank(action));
            }
            if (rank == 0) rank = 1;
            out.rank = rank;
            break;
        }
        case kvpolicy::KvPolicyActionId::HeadSharing:
        case kvpolicy::KvPolicyActionId::Dictionary:
        case kvpolicy::KvPolicyActionId::ErrorFeedback:
        case kvpolicy::KvPolicyActionId::Composed:
            return fail(reason, KvBridgeStatus::NoDataUnsupportedAction);
    }
    if (!kvtune::kv_compression_config_valid(out)) {
        return fail(reason, KvBridgeStatus::NoDataInvalidConfig);
    }
    if (reason != nullptr) *reason = "OK";
    return KvBridgeStatus::Ok;
}

} // namespace kvbridge
} // namespace cyber_llama
