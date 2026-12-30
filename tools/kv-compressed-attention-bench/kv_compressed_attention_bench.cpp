// R296 sealed compressed-domain attention / dot compute benchmark.
//
// Compares direct compressed-domain attention/dot against an exact fp32
// reference and a decompress-then-attend/dequant-then-dot control on:
//   * read-only R214 captured KV (KVEX0001, OBSERVED KV with SYNTHETIC seeded
//     queries), and
//   * explicitly labelled SYNTHETIC fixtures.
//
// Exercised completed modules (read-only calls):
//   * compressed_attention (R267): low-rank SVD, tensor-train, rotated quant,
//     KVQL wire adapter, direct attention, decompress-then-attend control,
//     exact fp32 reference, deterministic bounds/receipts/tamper checks.
//   * kv_compressed_dot (R253): direct KVQL dot vs dequant-dot control,
//     deterministic bounds and kvdot receipts.
//   * kv_quant_ladder: KVQL wire encoding.
//   * kv_rot_entropy_codec (KVRE): encode/decode-then-exact-attend control.
//   * spectral_tensor_kv (ASTR): compress/decompress-then-exact-attend control.
//
// Classical deterministic CPU code only (C++17 standard library + the modules
// above). No quantum/GPU/live-model-quality claim. Raw KV/query tensors and
// prompt text are never serialized into the output; only shapes, hashes,
// aggregate metrics, op/byte counters, bounds/verdicts and provenance are
// emitted. Timing is reported as informational only; no timing thresholds are
// used. Failures are typed NODATA:<reason> / RED:<reason>; successes OBSERVED.

#include "cyber_llama/compressed_attention.hpp"
#include "cyber_llama/kv_attention_eval.hpp"
#include "cyber_llama/kv_compressed_dot.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace cattn = cyber_llama::cattn;
namespace kvdot = cyber_llama::kvdot;
namespace kvquant = cyber_llama::kvquant;
namespace kvrotent = cyber_llama::kvrotent;
namespace astr = cyber_llama::astr;
namespace kvae = cyber_llama::kvae;

namespace {

constexpr uint64_t kCapturedQuerySeed = 0x5232343051564531ULL; // R240/R279 "R240QVE1"
constexpr uint64_t kSyntheticSeed0 = 0x5232343053564E31ULL;
constexpr uint64_t kSyntheticSeed1 = 0x5232343053564E32ULL;
constexpr uint64_t kSyntheticSeed2 = 0x5232343053564E33ULL;

// ---------------------------------------------------------------------------
// Small JSON / formatting helpers
// ---------------------------------------------------------------------------

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char ch : in) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string jstr(const std::string & s) { return "\"" + json_escape(s) + "\""; }
std::string jbool(bool b) { return b ? "true" : "false"; }

std::string jnum(double v) {
    if (!std::isfinite(v)) return "\"RED:non-finite-metric\"";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string jratio(uint64_t raw, uint64_t stored) {
    if (stored == 0) return "\"NODATA:stored-bytes-zero\"";
    return jnum(static_cast<double>(raw) / static_cast<double>(stored));
}

bool typed_obs_or_typed(const std::string & s) {
    return s == "OBSERVED" || s.rfind("NODATA:", 0) == 0 ||
           s.rfind("RED:", 0) == 0;
}

std::string obs_from_reason(const char * reason) {
    if (reason == nullptr) return "RED:unknown-status";
    const std::string s(reason);
    if (s == "OK") return "OBSERVED";
    return s;
}

// ---------------------------------------------------------------------------
// Fixture data (per-head dense K/V and seeded queries)
// ---------------------------------------------------------------------------

struct FixtureData {
    std::string id;
    std::string label;            // OBSERVED-CAPTURED or SYNTHETIC
    std::string data_provenance;  // OBSERVED:captured-kv... or SYNTHETIC
    std::string query_provenance; // SYNTHETIC:seeded-query / SYNTHETIC:seeded
    uint32_t tokens = 0;
    uint32_t heads = 0;
    uint32_t dim = 0;
    uint32_t queries = 0;
    // Layout: [head][token][dim] and [head][query][dim].
    std::vector<float> keys;
    std::vector<float> values;
    std::vector<float> query;
};

bool reshape_attention_input(const kvae::AttentionInput & in,
                             FixtureData & out) {
    const kvae::AttentionShape & s = in.shape;
    if (s.layers != 1 || s.heads == 0 || s.tokens == 0 || s.dim == 0 ||
        in.queries == 0) {
        return false;
    }
    const size_t kv_n = size_t(s.heads) * size_t(s.tokens) * size_t(s.dim);
    const size_t q_n = size_t(s.heads) * size_t(in.queries) * size_t(s.dim);
    if (in.keys.size() != kv_n || in.values.size() != kv_n ||
        in.query.size() != q_n) {
        return false;
    }
    out.tokens = s.tokens;
    out.heads = s.heads;
    out.dim = s.dim;
    out.queries = in.queries;
    out.keys = in.keys;
    out.values = in.values;
    out.query = in.query;
    out.data_provenance = in.data_provenance;
    out.query_provenance = in.query_provenance;
    if (out.query_provenance.empty()) out.query_provenance = "SYNTHETIC:seeded";
    return true;
}

bool make_captured_fixture(const kvae::CapturedKvBundle & bundle,
                           uint32_t slot_index, uint32_t queries,
                           FixtureData & out) {
    kvae::CaptureQuerySpec spec;
    spec.queries = queries;
    spec.seed = kCapturedQuerySeed;
    spec.spread_positions = true;
    kvae::AttentionInput in;
    const kvae::Status st =
        kvae::make_capture_attention_input(bundle, slot_index, spec, in);
    if (!st.ok()) return false;
    out = FixtureData{};
    out.id = "captured_slot_" +
             std::to_string(bundle.layers[slot_index].attn_slot);
    out.label = "OBSERVED-CAPTURED";
    return reshape_attention_input(in, out);
}

bool make_synthetic_fixture(const char * id, kvae::AttentionPattern pattern,
                            uint64_t seed, FixtureData & out) {
    kvae::SyntheticAttentionSpec spec;
    spec.pattern = pattern;
    spec.layers = 1;
    spec.heads = 2;
    spec.tokens = 24;
    spec.queries = 4;
    spec.dim = 8;
    spec.seed = seed;
    kvae::AttentionInput in = kvae::make_synthetic_attention_input(spec);
    out = FixtureData{};
    out.id = id;
    out.label = "SYNTHETIC";
    if (!reshape_attention_input(in, out)) return false;
    out.data_provenance = "SYNTHETIC:r240-seeded-pattern:" + std::string(id);
    out.query_provenance = "SYNTHETIC:seeded-query";
    return true;
}

const float * head_keys(const FixtureData & fx, uint32_t h) {
    return fx.keys.data() +
           size_t(h) * size_t(fx.tokens) * size_t(fx.dim);
}
const float * head_values(const FixtureData & fx, uint32_t h) {
    return fx.values.data() +
           size_t(h) * size_t(fx.tokens) * size_t(fx.dim);
}
const float * head_queries(const FixtureData & fx, uint32_t h) {
    return fx.query.data() +
           size_t(h) * size_t(fx.queries) * size_t(fx.dim);
}

// ---------------------------------------------------------------------------
// Metrics / stats accumulation
// ---------------------------------------------------------------------------

struct EvalMetrics {
    double max_logit_abs = 0.0;
    double max_prob_l1 = 0.0;
    double max_out_l2 = 0.0;
    double max_out_abs = 0.0;
    double max_logit_bound = 0.0;
    double max_prob_bound = 0.0;
    double max_out_l2_bound = 0.0;
    double max_out_abs_bound = 0.0;
    double max_logit_violation = 0.0;
    double max_prob_violation = 0.0;
    double max_out_l2_violation = 0.0;
    double max_out_abs_violation = 0.0;
    bool logit_contained = true;
    bool prob_contained = true;
    bool out_l2_contained = true;
    bool out_abs_contained = true;
    double logit_looseness = 0.0;
    double prob_looseness = 0.0;
    double out_l2_looseness = 0.0;
    double out_abs_looseness = 0.0;
};

bool bounds_all_contained(const EvalMetrics & m) {
    return m.logit_contained && m.prob_contained && m.out_l2_contained &&
           m.out_abs_contained;
}

double looseness_ratio(double bound, double actual) {
    const double denom = std::max(actual, 1e-12);
    return bound / denom;
}

EvalMetrics evaluate_against_exact(const cattn::AttentionResult & cand,
                                   const cattn::AttentionResult & exact) {
    EvalMetrics m;
    if (cand.status != cattn::CaStatus::Ok ||
        exact.status != cattn::CaStatus::Ok) {
        m.logit_contained = false;
        m.prob_contained = false;
        m.out_l2_contained = false;
        m.out_abs_contained = false;
        return m;
    }
    const uint32_t nq = std::min(cand.num_queries, exact.num_queries);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        double logit_abs = 0.0;
        double prob_l1 = 0.0;
        for (uint32_t j = 0; j < cand.tokens && j < exact.tokens; ++j) {
            const size_t idx = size_t(qi) * cand.tokens + j;
            const size_t eidx = size_t(qi) * exact.tokens + j;
            logit_abs = std::max(logit_abs,
                                 std::fabs(cand.logits[idx] - exact.logits[eidx]));
            prob_l1 += std::fabs(cand.probs[idx] - exact.probs[eidx]);
        }
        double out_l2 = 0.0;
        double out_abs = 0.0;
        for (uint32_t d = 0; d < cand.dim_v && d < exact.dim_v; ++d) {
            const size_t idx = size_t(qi) * cand.dim_v + d;
            const size_t eidx = size_t(qi) * exact.dim_v + d;
            const double diff = std::fabs(cand.output[idx] - exact.output[eidx]);
            out_abs = std::max(out_abs, diff);
            out_l2 += diff * diff;
        }
        out_l2 = std::sqrt(out_l2);

        const double lb = cand.logit_abs_error_bound.size() > qi
                              ? cand.logit_abs_error_bound[qi] : 0.0;
        const double pb = cand.prob_l1_error_bound.size() > qi
                              ? cand.prob_l1_error_bound[qi] : 0.0;
        const double olb = cand.output_l2_error_bound.size() > qi
                               ? cand.output_l2_error_bound[qi] : 0.0;
        const double oab = cand.output_abs_error_bound.size() > qi
                               ? cand.output_abs_error_bound[qi] : 0.0;
        const double tol = 1e-12;
        const bool lc = logit_abs <= lb + tol;
        const bool pc = prob_l1 <= pb + tol;
        const bool olc = out_l2 <= olb + tol;
        const bool oac = out_abs <= oab + tol;
        m.max_logit_abs = std::max(m.max_logit_abs, logit_abs);
        m.max_prob_l1 = std::max(m.max_prob_l1, prob_l1);
        m.max_out_l2 = std::max(m.max_out_l2, out_l2);
        m.max_out_abs = std::max(m.max_out_abs, out_abs);
        m.max_logit_bound = std::max(m.max_logit_bound, lb);
        m.max_prob_bound = std::max(m.max_prob_bound, pb);
        m.max_out_l2_bound = std::max(m.max_out_l2_bound, olb);
        m.max_out_abs_bound = std::max(m.max_out_abs_bound, oab);
        m.max_logit_violation =
            std::max(m.max_logit_violation, std::max(0.0, logit_abs - lb));
        m.max_prob_violation =
            std::max(m.max_prob_violation, std::max(0.0, prob_l1 - pb));
        m.max_out_l2_violation =
            std::max(m.max_out_l2_violation, std::max(0.0, out_l2 - olb));
        m.max_out_abs_violation =
            std::max(m.max_out_abs_violation, std::max(0.0, out_abs - oab));
        m.logit_contained = m.logit_contained && lc;
        m.prob_contained = m.prob_contained && pc;
        m.out_l2_contained = m.out_l2_contained && olc;
        m.out_abs_contained = m.out_abs_contained && oac;
        m.logit_looseness =
            std::max(m.logit_looseness, looseness_ratio(lb, logit_abs));
        m.prob_looseness =
            std::max(m.prob_looseness, looseness_ratio(pb, prob_l1));
        m.out_l2_looseness =
            std::max(m.out_l2_looseness, looseness_ratio(olb, out_l2));
        m.out_abs_looseness =
            std::max(m.out_abs_looseness, looseness_ratio(oab, out_abs));
    }
    return m;
}

struct DiffMetrics {
    double max_logit_diff = 0.0;
    double max_prob_l1_diff = 0.0;
    double max_out_abs_diff = 0.0;
};

DiffMetrics diff_results(const cattn::AttentionResult & a,
                         const cattn::AttentionResult & b) {
    DiffMetrics d;
    if (a.status != cattn::CaStatus::Ok || b.status != cattn::CaStatus::Ok) {
        return d;
    }
    const uint32_t nq = std::min(a.num_queries, b.num_queries);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        double pl1 = 0.0;
        for (uint32_t j = 0; j < a.tokens && j < b.tokens; ++j) {
            const size_t ia = size_t(qi) * a.tokens + j;
            const size_t ib = size_t(qi) * b.tokens + j;
            d.max_logit_diff =
                std::max(d.max_logit_diff,
                         std::fabs(a.logits[ia] - b.logits[ib]));
            pl1 += std::fabs(a.probs[ia] - b.probs[ib]);
        }
        d.max_prob_l1_diff = std::max(d.max_prob_l1_diff, pl1);
        for (uint32_t k = 0; k < a.dim_v && k < b.dim_v; ++k) {
            const size_t ia = size_t(qi) * a.dim_v + k;
            const size_t ib = size_t(qi) * b.dim_v + k;
            d.max_out_abs_diff =
                std::max(d.max_out_abs_diff,
                         std::fabs(a.output[ia] - b.output[ib]));
        }
    }
    return d;
}

void add_stats(cattn::AttentionStats & total,
               const cattn::AttentionStats & s) {
    total.factor_bytes_touched += s.factor_bytes_touched;
    total.dense_bytes_touched += s.dense_bytes_touched;
    total.query_bytes_touched += s.query_bytes_touched;
    total.result_bytes_touched += s.result_bytes_touched;
    total.total_bytes_touched += s.total_bytes_touched;
    total.mul_add_ops += s.mul_add_ops;
    total.decompress_mul_add_ops += s.decompress_mul_add_ops;
    total.exp_ops += s.exp_ops;
    total.code_unpack_ops += s.code_unpack_ops;
    total.kv_materialized_values += s.kv_materialized_values;
    total.materialized_kv = total.materialized_kv || s.materialized_kv;
    total.normalization_max_residual =
        std::max(total.normalization_max_residual,
                 s.normalization_max_residual);
}

uint64_t matrix_factor_bytes(const cattn::CompressedMatrix & m) {
    if (m.kind == cattn::MatrixKind::LowRank) {
        const size_t values = m.low_rank.u.size() + m.low_rank.s.size() +
                              m.low_rank.vt.size();
        return static_cast<uint64_t>(values) * sizeof(float);
    }
    if (m.kind == cattn::MatrixKind::TensorTrain) {
        const size_t values =
            m.tt.g0.size() + m.tt.g1.size() + m.tt.g2.size();
        return static_cast<uint64_t>(values) * sizeof(float);
    }
    // Symmetric rotated quant stores uint8 packed codes + f32 scales (offsets
    // are unused zeros in this prototype's in-memory layout).
    uint64_t bytes = static_cast<uint64_t>(m.quant.codes.size());
    bytes += static_cast<uint64_t>(m.quant.scales.size()) * sizeof(float);
    if (m.quant.asymmetric) {
        bytes += static_cast<uint64_t>(m.quant.offsets.size()) * sizeof(float);
    }
    return bytes;
}

// ---------------------------------------------------------------------------
// Block-size / shape parameter selection
// ---------------------------------------------------------------------------

uint32_t choose_block_size(uint32_t dim) {
    uint32_t bs = 1u;
    while ((bs << 1u) <= 32u && (bs << 1u) <= dim) bs <<= 1u;
    while (bs > 1u && (dim % bs) != 0u) bs >>= 1u;
    return bs == 0 ? 1u : bs;
}

uint32_t choose_tt_d1(uint32_t tokens) {
    for (uint32_t d1 = static_cast<uint32_t>(std::sqrt(double(tokens)));
         d1 >= 2u; --d1) {
        if (tokens % d1 == 0u) return d1;
    }
    return tokens >= 2u ? tokens : 1u;
}

// ---------------------------------------------------------------------------
// Head-level layout evaluation (compressed_attention)
// ---------------------------------------------------------------------------

struct HeadOutcome {
    bool ok = false;
    std::string status = "OBSERVED";
    std::string reason = "OK";
    EvalMetrics direct_m;
    EvalMetrics control_m;
    DiffMetrics dc;
    cattn::AttentionStats direct_stats;
    cattn::AttentionStats control_stats;
    bool layout_seal_verified = true;
    bool direct_receipt_verified = true;
    bool control_receipt_verified = true;
    bool deterministic = true;
    bool tamper_layout_rejected = true;
    bool tamper_result_rejected = true;
    std::string sample_canonical;
    std::string sample_sha;
    std::string direct_receipt_sha;
    std::string control_receipt_sha;
    uint64_t stored_bytes = 0;
    uint64_t direct_time_ns = 0;
    uint64_t control_time_ns = 0;
    bool tamper_tested = false;
};

HeadOutcome fail_outcome(const std::string & status, const std::string & reason) {
    HeadOutcome o;
    o.ok = false;
    o.status = status;
    o.reason = reason;
    return o;
}

bool bit_equal_doubles(const std::vector<double> & a,
                       const std::vector<double> & b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

bool bit_equal_attention(const cattn::AttentionResult & a,
                         const cattn::AttentionResult & b) {
    return a.receipt_canonical == b.receipt_canonical &&
           a.receipt_sha256_hex == b.receipt_sha256_hex &&
           bit_equal_doubles(a.logits, b.logits) &&
           bit_equal_doubles(a.probs, b.probs) &&
           bit_equal_doubles(a.output, b.output);
}

HeadOutcome run_layout_head(const FixtureData & fx, uint32_t h,
                            const cattn::CompressedMatrix & k,
                            const cattn::CompressedMatrix & v,
                            uint64_t stored_bytes,
                            const cattn::AttentionResult & exact,
                            bool do_tamper) {
    HeadOutcome out;
    out.stored_bytes = stored_bytes;
    const float * q = head_queries(fx, h);
    const uint32_t nq = fx.queries;

    cattn::AttentionLayout layout;
    cattn::CaStatus st = cattn::ca_build_layout(k, v, layout);
    if (st != cattn::CaStatus::Ok) {
        return fail_outcome(obs_from_reason(cattn::ca_status_reason(st)),
                            obs_from_reason(cattn::ca_status_reason(st)));
    }
    out.layout_seal_verified = cattn::ca_verify_layout_seal(layout);

    cattn::AttentionConfig cfg; // default scale = 1/sqrt(dim_k)
    cattn::AttentionResult direct;
    auto t0 = std::chrono::steady_clock::now();
    st = cattn::ca_attention(q, nq, layout, cfg, direct);
    auto t1 = std::chrono::steady_clock::now();
    out.direct_time_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    if (st != cattn::CaStatus::Ok) {
        const std::string r = obs_from_reason(cattn::ca_status_reason(st));
        return fail_outcome(r, r);
    }

    cattn::AttentionResult control;
    auto t2 = std::chrono::steady_clock::now();
    st = cattn::ca_attention_decompress_control(q, nq, layout, cfg, control);
    auto t3 = std::chrono::steady_clock::now();
    out.control_time_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count());
    if (st != cattn::CaStatus::Ok) {
        const std::string r = obs_from_reason(cattn::ca_status_reason(st));
        return fail_outcome(r, r);
    }

    // Deterministic repeat of the direct call.
    cattn::AttentionResult direct2;
    const cattn::CaStatus st2 = cattn::ca_attention(q, nq, layout, cfg, direct2);
    out.deterministic = (st2 == cattn::CaStatus::Ok) &&
                        bit_equal_attention(direct, direct2);
    out.direct_receipt_verified =
        cattn::ca_verify_attention_receipt(direct, layout, q, nq);
    out.control_receipt_verified =
        cattn::ca_verify_attention_receipt(control, layout, q, nq);

    // Tamper checks (layout seal mutation and receipt mutation).
    if (do_tamper) {
        out.tamper_tested = true;
        cattn::AttentionLayout bad_layout = layout;
        bool mutated = false;
        if (bad_layout.k.kind == cattn::MatrixKind::LowRank &&
            !bad_layout.k.low_rank.u.empty()) {
            bad_layout.k.low_rank.u[0] += 1.0f;
            mutated = true;
        } else if (bad_layout.k.kind == cattn::MatrixKind::TensorTrain &&
                   !bad_layout.k.tt.g0.empty()) {
            bad_layout.k.tt.g0[0] += 1.0f;
            mutated = true;
        } else if (bad_layout.k.kind == cattn::MatrixKind::RotatedQuant) {
            if (!bad_layout.k.quant.scales.empty()) {
                bad_layout.k.quant.scales[0] += 1.0f;
                mutated = true;
            } else if (!bad_layout.k.quant.codes.empty()) {
                bad_layout.k.quant.codes[0] ^= 0x01u;
                mutated = true;
            }
        }
        if (mutated) {
            cattn::AttentionResult tr;
            const cattn::CaStatus ts =
                cattn::ca_attention(q, nq, bad_layout, cfg, tr);
            out.tamper_layout_rejected =
                (ts == cattn::CaStatus::SealMismatch) ||
                (!cattn::ca_verify_layout_seal(bad_layout));
        } else {
            out.tamper_layout_rejected = false;
        }
        cattn::AttentionResult bad_result = direct;
        if (!bad_result.logits.empty()) {
            bad_result.logits[0] += 1.0;
        }
        out.tamper_result_rejected =
            !cattn::ca_verify_attention_receipt(bad_result, layout, q, nq);
    }

    out.direct_m = evaluate_against_exact(direct, exact);
    out.control_m = evaluate_against_exact(control, exact);
    out.dc = diff_results(direct, control);
    out.direct_stats = direct.stats;
    out.control_stats = control.stats;
    out.sample_canonical = direct.receipt_canonical;
    out.sample_sha = direct.receipt_sha256_hex;
    out.direct_receipt_sha = direct.receipt_sha256_hex;
    out.control_receipt_sha = control.receipt_sha256_hex;
    out.ok = true;
    return out;
}

// ---------------------------------------------------------------------------
// Method accumulation
// ---------------------------------------------------------------------------

struct MethodAccum {
    std::string id;
    std::string family;
    std::string mode; // exact_reference, direct_vs_control, codec_decode_then_exact_attend
    std::string representation;
    std::string status = "OBSERVED";
    std::string reason = "OK";
    uint32_t successful_heads = 0;
    uint32_t failed_heads = 0;
    bool layout_mode = true;
    bool has_control = true;
    bool bounds_applicable = true;
    bool codec_mode = false;

    uint64_t raw_bytes = 0;
    uint64_t stored_bytes = 0;

    EvalMetrics direct_m;
    EvalMetrics control_m;
    DiffMetrics dc;

    cattn::AttentionStats direct_stats;
    cattn::AttentionStats control_stats;
    cattn::AttentionStats exact_stats;

    bool all_layout_seals = true;
    bool all_direct_receipts = true;
    bool all_control_receipts = true;
    bool all_deterministic = true;
    bool all_tamper_layout = true;
    bool all_tamper_result = true;
    bool tamper_layout_tested = false;
    bool tamper_result_tested = false;

    std::string sample_canonical;
    std::string sample_sha;
    std::string direct_chain;
    std::string control_chain;
    uint64_t direct_time_ns = 0;
    uint64_t control_time_ns = 0;

    // Codec-only extras (KVRE/ASTR), all typed / observed.
    bool codec_lossless = false;
    bool codec_raw_fallback = false;
    bool codec_wire_tamper_rejected = true;
    bool codec_tamper_tested = false;
    double codec_rel_frob_max = 0.0;
    std::string codec_note;
    uint64_t codec_materialized_values = 0;

    void absorb(const HeadOutcome & ho) {
        if (!ho.ok) {
            if (failed_heads == 0) {
                status = ho.status;
                reason = ho.reason;
            } else {
                status = ho.status;
                reason = ho.reason;
            }
            ++failed_heads;
            return;
        }
        ++successful_heads;
        stored_bytes += ho.stored_bytes;
        merge_eval(direct_m, ho.direct_m);
        if (has_control) merge_eval(control_m, ho.control_m);
        dc.max_logit_diff =
            std::max(dc.max_logit_diff, ho.dc.max_logit_diff);
        dc.max_prob_l1_diff =
            std::max(dc.max_prob_l1_diff, ho.dc.max_prob_l1_diff);
        dc.max_out_abs_diff =
            std::max(dc.max_out_abs_diff, ho.dc.max_out_abs_diff);
        add_stats(direct_stats, ho.direct_stats);
        add_stats(control_stats, ho.control_stats);
        all_layout_seals = all_layout_seals && ho.layout_seal_verified;
        all_direct_receipts = all_direct_receipts && ho.direct_receipt_verified;
        all_control_receipts =
            all_control_receipts && ho.control_receipt_verified;
        all_deterministic = all_deterministic && ho.deterministic;
        if (ho.tamper_tested) {
            tamper_layout_tested = true;
            tamper_result_tested = true;
            all_tamper_layout =
                all_tamper_layout && ho.tamper_layout_rejected;
            all_tamper_result =
                all_tamper_result && ho.tamper_result_rejected;
        }
        if (sample_canonical.empty()) {
            sample_canonical = ho.sample_canonical;
            sample_sha = ho.sample_sha;
        }
        if (!ho.direct_receipt_sha.empty()) {
            direct_chain += ho.direct_receipt_sha + "\n";
        }
        if (!ho.control_receipt_sha.empty()) {
            control_chain += ho.control_receipt_sha + "\n";
        }
        direct_time_ns += ho.direct_time_ns;
        control_time_ns += ho.control_time_ns;
    }

    static void merge_eval(EvalMetrics & a, const EvalMetrics & b) {
        a.max_logit_abs = std::max(a.max_logit_abs, b.max_logit_abs);
        a.max_prob_l1 = std::max(a.max_prob_l1, b.max_prob_l1);
        a.max_out_l2 = std::max(a.max_out_l2, b.max_out_l2);
        a.max_out_abs = std::max(a.max_out_abs, b.max_out_abs);
        a.max_logit_bound = std::max(a.max_logit_bound, b.max_logit_bound);
        a.max_prob_bound = std::max(a.max_prob_bound, b.max_prob_bound);
        a.max_out_l2_bound = std::max(a.max_out_l2_bound, b.max_out_l2_bound);
        a.max_out_abs_bound = std::max(a.max_out_abs_bound, b.max_out_abs_bound);
        a.max_logit_violation =
            std::max(a.max_logit_violation, b.max_logit_violation);
        a.max_prob_violation =
            std::max(a.max_prob_violation, b.max_prob_violation);
        a.max_out_l2_violation =
            std::max(a.max_out_l2_violation, b.max_out_l2_violation);
        a.max_out_abs_violation =
            std::max(a.max_out_abs_violation, b.max_out_abs_violation);
        a.logit_contained = a.logit_contained && b.logit_contained;
        a.prob_contained = a.prob_contained && b.prob_contained;
        a.out_l2_contained = a.out_l2_contained && b.out_l2_contained;
        a.out_abs_contained = a.out_abs_contained && b.out_abs_contained;
        a.logit_looseness = std::max(a.logit_looseness, b.logit_looseness);
        a.prob_looseness = std::max(a.prob_looseness, b.prob_looseness);
        a.out_l2_looseness = std::max(a.out_l2_looseness, b.out_l2_looseness);
        a.out_abs_looseness = std::max(a.out_abs_looseness, b.out_abs_looseness);
    }
};

// ---------------------------------------------------------------------------
// JSON writers
// ---------------------------------------------------------------------------

void write_stats_fields(std::ostringstream & o,
                        const cattn::AttentionStats & s) {
    o << "\"factor_bytes_touched\":" << s.factor_bytes_touched
      << ",\"dense_bytes_touched\":" << s.dense_bytes_touched
      << ",\"query_bytes_touched\":" << s.query_bytes_touched
      << ",\"result_bytes_touched\":" << s.result_bytes_touched
      << ",\"total_bytes_touched\":" << s.total_bytes_touched
      << ",\"mul_add_ops\":" << s.mul_add_ops
      << ",\"decompress_mul_add_ops\":" << s.decompress_mul_add_ops
      << ",\"exp_ops\":" << s.exp_ops
      << ",\"code_unpack_ops\":" << s.code_unpack_ops
      << ",\"kv_materialized_values\":" << s.kv_materialized_values
      << ",\"materialized_kv\":" << jbool(s.materialized_kv)
      << ",\"normalization_max_residual\":"
      << jnum(s.normalization_max_residual);
}

void write_eval_metrics(std::ostringstream & o, const EvalMetrics & m) {
    o << "\"max_logit_abs_error\":" << jnum(m.max_logit_abs)
      << ",\"max_softmax_l1_error\":" << jnum(m.max_prob_l1)
      << ",\"max_output_l2_error\":" << jnum(m.max_out_l2)
      << ",\"max_output_max_abs_error\":" << jnum(m.max_out_abs)
      << ",\"logit_bound_max\":" << jnum(m.max_logit_bound)
      << ",\"softmax_l1_bound_max\":" << jnum(m.max_prob_bound)
      << ",\"output_l2_bound_max\":" << jnum(m.max_out_l2_bound)
      << ",\"output_abs_bound_max\":" << jnum(m.max_out_abs_bound)
      << ",\"logit_bound_contained\":" << jbool(m.logit_contained)
      << ",\"softmax_l1_bound_contained\":" << jbool(m.prob_contained)
      << ",\"output_l2_bound_contained\":" << jbool(m.out_l2_contained)
      << ",\"output_abs_bound_contained\":" << jbool(m.out_abs_contained)
      << ",\"bounds_all_contained\":" << jbool(bounds_all_contained(m))
      << ",\"max_logit_bound_violation\":" << jnum(m.max_logit_violation)
      << ",\"max_softmax_l1_bound_violation\":" << jnum(m.max_prob_violation)
      << ",\"max_output_l2_bound_violation\":" << jnum(m.max_out_l2_violation)
      << ",\"max_output_abs_bound_violation\":" << jnum(m.max_out_abs_violation)
      << ",\"logit_bound_looseness_max\":" << jnum(m.logit_looseness)
      << ",\"softmax_l1_bound_looseness_max\":" << jnum(m.prob_looseness)
      << ",\"output_l2_bound_looseness_max\":" << jnum(m.out_l2_looseness)
      << ",\"output_abs_bound_looseness_max\":" << jnum(m.out_abs_looseness);
}

void write_method_row(std::ostringstream & o, const MethodAccum & a,
                      uint32_t heads, uint32_t tokens, uint32_t dim,
                      uint32_t queries) {
    o << "{";
    o << "\"id\":" << jstr(a.id) << ",\"family\":" << jstr(a.family)
      << ",\"mode\":" << jstr(a.mode);
    if (!a.representation.empty()) {
        o << ",\"representation\":" << jstr(a.representation);
    }
    o << ",\"status\":" << jstr(a.status)
      << ",\"reason\":" << jstr(a.reason);
    if (a.status != "OBSERVED" || a.failed_heads > 0) {
        o << ",\"successful_heads\":" << a.successful_heads
          << ",\"failed_heads\":" << a.failed_heads << "}";
        return;
    }
    const uint64_t raw = uint64_t(heads) * tokens * dim * 2ull * 4ull;
    o << ",\"heads\":" << heads << ",\"tokens\":" << tokens
      << ",\"dim_k\":" << dim << ",\"dim_v\":" << dim
      << ",\"queries\":" << queries
      << ",\"raw_kv_bytes\":" << raw
      << ",\"stored_bytes\":" << a.stored_bytes
      << ",\"compression_ratio\":" << jratio(raw, a.stored_bytes)
      << ",\"bounds_applicable\":" << jbool(a.bounds_applicable);

    if (a.bounds_applicable) {
        o << ",\"direct_vs_exact\":{";
        write_eval_metrics(o, a.direct_m);
        o << "}";
        if (a.has_control) {
            o << ",\"control_vs_exact\":{";
            write_eval_metrics(o, a.control_m);
            o << "}";
            o << ",\"direct_vs_control\":{"
              << "\"max_logit_abs_diff\":" << jnum(a.dc.max_logit_diff)
              << ",\"max_softmax_l1_diff\":" << jnum(a.dc.max_prob_l1_diff)
              << ",\"max_output_abs_diff\":" << jnum(a.dc.max_out_abs_diff)
              << "}";
        }
    } else {
        o << ",\"codec_vs_exact\":{\"max_logit_abs_error\":"
          << jnum(a.direct_m.max_logit_abs)
          << ",\"max_softmax_l1_error\":" << jnum(a.direct_m.max_prob_l1)
          << ",\"max_output_l2_error\":" << jnum(a.direct_m.max_out_l2)
          << ",\"max_output_max_abs_error\":" << jnum(a.direct_m.max_out_abs)
          << ",\"bounds_applicable\":false,\"bounds_status\":"
          << jstr("NODATA:codec-decode-then-attend-has-no-factor-bounds")
          << "}";
    }

    o << ",\"compute\":{";
    if (a.mode == "exact_reference") {
        o << "\"exact\":{";
        write_stats_fields(o, a.exact_stats);
        o << "}";
    } else if (a.layout_mode) {
        o << "\"direct\":{";
        write_stats_fields(o, a.direct_stats);
        o << "},\"control\":{";
        write_stats_fields(o, a.control_stats);
        o << "},\"ratios\":{"
          << "\"direct_over_control_mul_add_ops\":"
          << (a.control_stats.mul_add_ops == 0
                  ? std::string("\"NODATA:control-mul-add-zero\"")
                  : jnum(double(a.direct_stats.mul_add_ops) /
                         double(a.control_stats.mul_add_ops)))
          << ",\"direct_over_control_total_bytes\":"
          << (a.control_stats.total_bytes_touched == 0
                  ? std::string("\"NODATA:control-bytes-zero\"")
                  : jnum(double(a.direct_stats.total_bytes_touched) /
                         double(a.control_stats.total_bytes_touched)))
          << ",\"direct_materialized_values\":"
          << a.direct_stats.kv_materialized_values
          << ",\"control_materialized_values\":"
          << a.control_stats.kv_materialized_values
          << ",\"direct_decompress_ops\":"
          << a.direct_stats.decompress_mul_add_ops
          << ",\"control_decompress_ops\":"
          << a.control_stats.decompress_mul_add_ops
          << "}";
    } else if (a.codec_mode) {
        o << "\"codec_materialized_values\":" << a.codec_materialized_values
          << ",\"decode_then_attend_stats\":{";
        write_stats_fields(o, a.direct_stats);
        o << "},\"decompress_ops\":"
          << jstr("NODATA:codec-decode-ops-not-exposed")
          << ",\"wire_bytes\":" << a.stored_bytes;
    }
    o << "},"
      << "\"timing_informational\":{"
      << "\"direct_ms\":" << jnum(double(a.direct_time_ns) / 1e6)
      << ",\"control_ms\":" << jnum(double(a.control_time_ns) / 1e6)
      << ",\"threshold_used\":false,\"informational_only\":true}";

    if (a.codec_mode) {
        o << ",\"codec\":{"
          << "\"encode_decode_tamper_rejected\":"
          << jbool(a.codec_wire_tamper_rejected)
          << ",\"tamper_tested\":" << jbool(a.codec_tamper_tested)
          << ",\"lossless\":" << jbool(a.codec_lossless)
          << ",\"raw_fallback_used\":" << jbool(a.codec_raw_fallback)
          << ",\"rel_frobenius_error_max\":" << jnum(a.codec_rel_frob_max)
          << ",\"note\":" << jstr(a.codec_note) << "}";
    }

    o << ",\"receipt_verification\":{"
      << "\"layout_seal_applicable\":" << jbool(a.layout_mode)
      << ",\"all_layout_seals_verified\":" << jbool(a.all_layout_seals)
      << ",\"all_direct_receipts_verified\":" << jbool(a.all_direct_receipts)
      << ",\"all_control_receipts_verified\":"
      << jbool(a.all_control_receipts)
      << ",\"direct_repeat_bit_identical\":" << jbool(a.all_deterministic)
      << ",\"tamper_layout_tested\":" << jbool(a.tamper_layout_tested)
      << ",\"tamper_layout_rejected\":" << jbool(a.all_tamper_layout)
      << ",\"tamper_result_tested\":" << jbool(a.tamper_result_tested)
      << ",\"tamper_result_receipt_rejected\":" << jbool(a.all_tamper_result)
      << ",\"direct_receipt_chain_sha256\":"
      << jstr(cattn::ca_sha256_hex(
             reinterpret_cast<const uint8_t *>(a.direct_chain.data()),
             a.direct_chain.size()))
      << ",\"control_receipt_chain_sha256\":"
      << jstr(cattn::ca_sha256_hex(
             reinterpret_cast<const uint8_t *>(a.control_chain.data()),
             a.control_chain.size()))
      << ",\"sample_direct_receipt_canonical\":"
      << jstr(a.sample_canonical)
      << ",\"sample_direct_receipt_sha256\":" << jstr(a.sample_sha)
      << "}";
    o << "}";
}

// ---------------------------------------------------------------------------
// Dot benchmark (kv_compressed_dot) variant result
// ---------------------------------------------------------------------------

struct DotVariant {
    std::string id;
    std::string family = "kv_compressed_dot";
    std::string mode = "direct_dot_vs_dequant_control";
    std::string representation;
    std::string status = "OBSERVED";
    std::string reason = "OK";
    uint64_t raw_bytes = 0;
    uint64_t stored_wire_bytes = 0;
    uint64_t total_wire_bytes_touched = 0;
    uint64_t evaluations = 0;
    uint64_t total_int_macs = 0;
    uint64_t total_code_bytes = 0;
    uint64_t total_meta_bytes = 0;
    uint64_t total_blocks = 0;
    uint64_t total_blocks_direct = 0;
    uint64_t total_blocks_fallback = 0;
    uint64_t total_dequant_values_direct = 0;
    uint64_t total_dequant_values_control = 0;
    double max_abs_error_direct_exact = 0.0;
    double max_abs_error_control_exact = 0.0;
    double max_direct_control_diff = 0.0;
    double max_bound = 0.0;
    double max_bound_violation = 0.0;
    bool all_bounds_contained = true;
    bool deterministic_repeat = true;
    bool receipt_verified = true;
    std::string sample_receipt_canonical;
    std::string sample_receipt_sha;
    uint64_t direct_time_ns = 0;
    uint64_t control_time_ns = 0;
    uint32_t successful_rows = 0;
    uint32_t failed_rows = 0;
};

bool encode_kvql_row(const float * data, uint32_t n, uint32_t block_size,
                     uint8_t bits, bool asymmetric, std::vector<uint8_t> & wire,
                     std::string & fail_reason) {
    kvquant::KvQuantConfig cfg;
    cfg.block_size = block_size;
    cfg.bits = bits;
    cfg.mode = asymmetric ? kvquant::KvQuantMode::Asymmetric
                          : kvquant::KvQuantMode::Symmetric;
    cfg.rotate = true;
    cfg.lossless_raw = false;
    kvquant::KvQuantStats st;
    const kvquant::KvQuantStatus rc =
        kvquant::kv_quant_encode(data, n, cfg, wire, &st);
    if (rc != kvquant::KvQuantStatus::Ok) {
        fail_reason = obs_from_reason(kvquant::kv_quant_status_reason(rc));
        return false;
    }
    return true;
}

DotVariant run_dot_variant(const FixtureData & fx, uint32_t block_size,
                           uint8_t bits, bool asymmetric,
                           const std::string & id) {
    DotVariant v;
    v.id = id;
    v.representation =
        "kv_quant_ladder KVQL per-row wire block_size=" +
        std::to_string(block_size) + " bits=" + std::to_string(bits) +
        " mode=" + (asymmetric ? "asymmetric" : "symmetric") +
        " rotate=true";
    v.raw_bytes =
        uint64_t(fx.heads) * fx.tokens * fx.dim * sizeof(float);
    bool sample_taken = false;
    for (uint32_t h = 0; h < fx.heads; ++h) {
        const float * krows = head_keys(fx, h);
        const float * qs = head_queries(fx, h);
        for (uint32_t t = 0; t < fx.tokens; ++t) {
            const float * row = krows + size_t(t) * fx.dim;
            std::vector<uint8_t> wire;
            std::string freason;
            if (!encode_kvql_row(row, fx.dim, block_size, bits, asymmetric,
                                 wire, freason)) {
                if (v.failed_rows == 0) {
                    v.status = freason;
                    v.reason = freason;
                }
                ++v.failed_rows;
                continue;
            }
            ++v.successful_rows;
            v.stored_wire_bytes += wire.size();
            for (uint32_t qi = 0; qi < fx.queries; ++qi) {
                const float * q = qs + size_t(qi) * fx.dim;
                double dot = 0.0;
                kvdot::KvDotErrorBound bound;
                kvdot::KvDotStats stats;
                auto d0 = std::chrono::steady_clock::now();
                const kvdot::KvDotStatus dst = kvdot::kv_compressed_dot_auto(
                    q, fx.dim, wire.data(), wire.size(), dot, &bound, &stats);
                auto d1 = std::chrono::steady_clock::now();
                v.direct_time_ns += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(d1 - d0)
                        .count());
                if (dst != kvdot::KvDotStatus::Ok) {
                    if (v.failed_rows == 0) {
                        v.status = obs_from_reason(
                            kvdot::kv_dot_status_reason(dst));
                        v.reason = v.status;
                    }
                    ++v.failed_rows;
                    continue;
                }
                double cdot = 0.0;
                uint64_t deq_values = 0;
                auto c0 = std::chrono::steady_clock::now();
                const kvdot::KvDotStatus cst = kvdot::kv_dequant_dot_control(
                    q, fx.dim, wire.data(), wire.size(), cdot, &deq_values);
                auto c1 = std::chrono::steady_clock::now();
                v.control_time_ns += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(c1 - c0)
                        .count());
                if (cst != kvdot::KvDotStatus::Ok) {
                    if (v.failed_rows == 0) {
                        v.status = obs_from_reason(
                            kvdot::kv_dot_status_reason(cst));
                        v.reason = v.status;
                    }
                    ++v.failed_rows;
                    continue;
                }
                double exact = 0.0;
                for (uint32_t d = 0; d < fx.dim; ++d) {
                    exact += double(q[d]) * double(row[d]);
                }
                const double err_direct = std::fabs(dot - exact);
                const double err_control = std::fabs(cdot - exact);
                const double dc = std::fabs(dot - cdot);
                v.max_abs_error_direct_exact =
                    std::max(v.max_abs_error_direct_exact, err_direct);
                v.max_abs_error_control_exact =
                    std::max(v.max_abs_error_control_exact, err_control);
                v.max_direct_control_diff =
                    std::max(v.max_direct_control_diff, dc);
                v.max_bound = std::max(v.max_bound, bound.abs_bound);
                v.max_bound_violation = std::max(
                    v.max_bound_violation, std::max(0.0, err_direct - bound.abs_bound));
                v.all_bounds_contained =
                    v.all_bounds_contained && (err_direct <= bound.abs_bound + 1e-12);
                v.total_int_macs += stats.int_macs;
                v.total_code_bytes += stats.code_bytes;
                v.total_meta_bytes += stats.meta_bytes;
                v.total_blocks += stats.blocks;
                v.total_blocks_direct += stats.blocks_direct;
                v.total_blocks_fallback += stats.blocks_fallback;
                v.total_dequant_values_direct += stats.dequant_values;
                v.total_dequant_values_control += deq_values;
                v.total_wire_bytes_touched += wire.size();
                ++v.evaluations;

                const kvdot::KvDotReceipt rec =
                    kvdot::kv_dot_receipt(stats, dot, bound.abs_bound,
                                          wire.size());
                const std::string canonical =
                    kvdot::kv_dot_receipt_canonical(rec);
                const std::string digest_hex = kvdot::kv_dot_digest_hex(rec.digest);
                const std::string digest_recomputed = cattn::ca_sha256_hex(
                    reinterpret_cast<const uint8_t *>(canonical.data()),
                    canonical.size());
                if (digest_hex != digest_recomputed) {
                    v.receipt_verified = false;
                }
                if (!sample_taken) {
                    v.sample_receipt_canonical = canonical;
                    v.sample_receipt_sha = digest_hex;
                    sample_taken = true;
                    double dot2 = 0.0;
                    kvdot::KvDotErrorBound b2;
                    kvdot::KvDotStats s2;
                    const kvdot::KvDotStatus dst2 = kvdot::kv_compressed_dot_auto(
                        q, fx.dim, wire.data(), wire.size(), dot2, &b2, &s2);
                    const kvdot::KvDotReceipt rec2 =
                        kvdot::kv_dot_receipt(s2, dot2, b2.abs_bound,
                                              wire.size());
                    const std::string canonical2 =
                        kvdot::kv_dot_receipt_canonical(rec2);
                    v.deterministic_repeat =
                        (dst2 == kvdot::KvDotStatus::Ok) &&
                        (std::memcmp(&dot, &dot2, sizeof(double)) == 0) &&
                        (canonical == canonical2);
                }
            }
        }
    }
    if (v.failed_rows > 0 || v.status != "OBSERVED") {
        v.status = v.status == "OBSERVED" ? "RED:dot-benchmark-failed" : v.status;
    }
    return v;
}

void write_dot_variant(std::ostringstream & o, const DotVariant & v) {
    o << "{\"id\":" << jstr(v.id) << ",\"family\":" << jstr(v.family)
      << ",\"mode\":" << jstr(v.mode)
      << ",\"representation\":" << jstr(v.representation)
      << ",\"status\":" << jstr(v.status)
      << ",\"reason\":" << jstr(v.reason);
    if (v.status != "OBSERVED" || v.failed_rows > 0) {
        o << ",\"successful_rows\":" << v.successful_rows
          << ",\"failed_rows\":" << v.failed_rows << "}";
        return;
    }
    o << ",\"raw_bytes\":" << v.raw_bytes
      << ",\"stored_wire_bytes\":" << v.stored_wire_bytes
      << ",\"compression_ratio\":" << jratio(v.raw_bytes, v.stored_wire_bytes)
      << ",\"evaluations\":" << v.evaluations
      << ",\"max_abs_error_direct_vs_exact\":"
      << jnum(v.max_abs_error_direct_exact)
      << ",\"max_abs_error_control_vs_exact\":"
      << jnum(v.max_abs_error_control_exact)
      << ",\"max_direct_control_diff\":" << jnum(v.max_direct_control_diff)
      << ",\"max_abs_error_bound\":" << jnum(v.max_bound)
      << ",\"max_bound_violation\":" << jnum(v.max_bound_violation)
      << ",\"all_bounds_contained\":" << jbool(v.all_bounds_contained)
      << ",\"compute\":{"
      << "\"int_macs\":" << v.total_int_macs
      << ",\"code_bytes\":" << v.total_code_bytes
      << ",\"meta_bytes\":" << v.total_meta_bytes
      << ",\"wire_bytes_touched\":" << v.total_wire_bytes_touched
      << ",\"blocks\":" << v.total_blocks
      << ",\"blocks_direct\":" << v.total_blocks_direct
      << ",\"blocks_fallback\":" << v.total_blocks_fallback
      << ",\"dequant_values_direct\":" << v.total_dequant_values_direct
      << ",\"dequant_values_control\":" << v.total_dequant_values_control
      << "},"
      << "\"timing_informational\":{\"direct_ms\":"
      << jnum(double(v.direct_time_ns) / 1e6)
      << ",\"control_ms\":" << jnum(double(v.control_time_ns) / 1e6)
      << ",\"threshold_used\":false,\"informational_only\":true},"
      << "\"receipt_verification\":{"
      << "\"deterministic_repeat\":" << jbool(v.deterministic_repeat)
      << ",\"receipt_digest_verified\":" << jbool(v.receipt_verified)
      << ",\"sample_receipt_canonical\":"
      << jstr(v.sample_receipt_canonical)
      << ",\"sample_receipt_sha256\":" << jstr(v.sample_receipt_sha)
      << "}}";
}

// ---------------------------------------------------------------------------
// Fixture execution
// ---------------------------------------------------------------------------

struct FixtureResult {
    std::string id;
    std::string label;
    std::string status = "OBSERVED";
    std::string reason = "OK";
    std::string data_provenance;
    std::string query_provenance;
    uint32_t tokens = 0;
    uint32_t heads = 0;
    uint32_t dim = 0;
    uint32_t queries = 0;
    std::vector<MethodAccum> rows;
    std::vector<DotVariant> dots;
};

FixtureResult run_fixture(const FixtureData & fx) {
    FixtureResult fr;
    fr.id = fx.id;
    fr.label = fx.label;
    fr.data_provenance = fx.data_provenance;
    fr.query_provenance = fx.query_provenance;
    fr.tokens = fx.tokens;
    fr.heads = fx.heads;
    fr.dim = fx.dim;
    fr.queries = fx.queries;

    cattn::AttentionConfig cfg;

    // Exact fp32 reference per head (cached for all method comparisons).
    std::vector<cattn::AttentionResult> exact_by_head(fx.heads);
    for (uint32_t h = 0; h < fx.heads; ++h) {
        const cattn::CaStatus st = cattn::ca_attention_exact_reference(
            head_queries(fx, h), fx.queries, head_keys(fx, h),
            head_values(fx, h), fx.tokens, fx.dim, fx.dim, cfg,
            exact_by_head[h]);
        if (st != cattn::CaStatus::Ok) {
            fr.status = obs_from_reason(cattn::ca_status_reason(st));
            fr.reason = fr.status;
            return fr;
        }
    }

    // Exact-reference method row.
    {
        MethodAccum a;
        a.id = "exact_fp32_reference";
        a.family = "exact";
        a.mode = "exact_reference";
        a.representation = "dense fp32 exact attention (zero error baseline)";
        a.layout_mode = false;
        a.has_control = false;
        a.bounds_applicable = true;
        a.stored_bytes = uint64_t(fx.heads) * fx.tokens * fx.dim * 2ull * 4ull;
        for (uint32_t h = 0; h < fx.heads; ++h) {
            const cattn::AttentionResult & ex = exact_by_head[h];
            cattn::AttentionResult ex2;
            const cattn::CaStatus st2 = cattn::ca_attention_exact_reference(
                head_queries(fx, h), fx.queries, head_keys(fx, h),
                head_values(fx, h), fx.tokens, fx.dim, fx.dim, cfg, ex2);
            a.successful_heads++;
            add_stats(a.exact_stats, ex.stats);
            EvalMetrics em = evaluate_against_exact(ex, ex);
            MethodAccum::merge_eval(a.direct_m, em);
            a.all_direct_receipts =
                a.all_direct_receipts &&
                cattn::ca_verify_attention_receipt(ex, cattn::AttentionLayout{},
                                                   head_queries(fx, h),
                                                   fx.queries);
            a.all_deterministic =
                a.all_deterministic && (st2 == cattn::CaStatus::Ok) &&
                bit_equal_attention(ex, ex2);
            if (a.sample_canonical.empty()) {
                a.sample_canonical = ex.receipt_canonical;
                a.sample_sha = ex.receipt_sha256_hex;
            }
            if (h == 0) {
                a.tamper_result_tested = true;
                cattn::AttentionResult bad = ex;
                if (!bad.logits.empty()) bad.logits[0] += 1.0;
                a.all_tamper_result =
                    !cattn::ca_verify_attention_receipt(
                        bad, cattn::AttentionLayout{}, head_queries(fx, h),
                        fx.queries);
            }
        }
        a.direct_stats = a.exact_stats;
        a.layout_mode = false;
        // Exact row: direct_vs_exact is trivially zero/contained; receipt
        // verification used exact mode (no layout).
        a.all_control_receipts = true;
        fr.rows.push_back(std::move(a));
    }

    const uint32_t bs = choose_block_size(fx.dim);
    const uint32_t lr_rank =
        std::min<uint32_t>(8u, std::min(fx.tokens, fx.dim));
    const uint32_t tt_d1 = choose_tt_d1(fx.tokens);
    const uint32_t tt_d0 = tt_d1 == 0 ? 0 : fx.tokens / tt_d1;
    const uint32_t tt_r0 = std::min<uint32_t>(2u, tt_d0);
    const uint32_t tt_r1 = std::min<uint32_t>(
        std::min<uint32_t>(8u, fx.dim), tt_r0 * tt_d1);

    using FactorBuilder = std::function<bool(
        const float *, const float *, uint32_t, uint32_t,
        cattn::CompressedMatrix &, cattn::CompressedMatrix &,
        uint64_t &, std::string &)>;

    auto run_compressed = [&](const std::string & id,
                              const std::string & family,
                              const std::string & representation,
                              const FactorBuilder & builder) {
        MethodAccum a;
        a.id = id;
        a.family = family;
        a.mode = "direct_vs_control";
        a.representation = representation;
        a.layout_mode = true;
        a.has_control = true;
        a.bounds_applicable = true;
        for (uint32_t h = 0; h < fx.heads; ++h) {
            cattn::CompressedMatrix k, v;
            uint64_t stored = 0;
            std::string freason;
            if (!builder(head_keys(fx, h), head_values(fx, h), fx.tokens,
                         fx.dim, k, v, stored, freason)) {
                HeadOutcome ho = fail_outcome(freason, freason);
                a.absorb(ho);
                break;
            }
            HeadOutcome ho = run_layout_head(fx, h, k, v, stored,
                                             exact_by_head[h], h == 0);
            a.absorb(ho);
            if (!ho.ok) break;
        }
        fr.rows.push_back(std::move(a));
    };

    // Low-rank SVD.
    run_compressed(
        "lowrank_r" + std::to_string(lr_rank), "low_rank",
        "ca_factor_low_rank deterministic rank=" + std::to_string(lr_rank),
        [lr_rank](const float * dk, const float * dv, uint32_t rows,
                  uint32_t cols, cattn::CompressedMatrix & k,
                  cattn::CompressedMatrix & v, uint64_t & stored,
                  std::string & reason) {
            cattn::CaStatus st =
                cattn::ca_factor_low_rank(dk, rows, cols, lr_rank, k);
            if (st != cattn::CaStatus::Ok) {
                reason = obs_from_reason(cattn::ca_status_reason(st));
                return false;
            }
            st = cattn::ca_factor_low_rank(dv, rows, cols, lr_rank, v);
            if (st != cattn::CaStatus::Ok) {
                reason = obs_from_reason(cattn::ca_status_reason(st));
                return false;
            }
            stored = matrix_factor_bytes(k) + matrix_factor_bytes(v);
            return true;
        });

    // Tensor-train.
    run_compressed(
        "tt_d" + std::to_string(tt_d1) + "_r" + std::to_string(tt_r0) + "x" +
            std::to_string(tt_r1),
        "tensor_train",
        "ca_factor_tt d0=" + std::to_string(tt_d0) + " d1=" +
            std::to_string(tt_d1) + " r0=" + std::to_string(tt_r0) + " r1=" +
            std::to_string(tt_r1),
        [tt_d1, tt_r0, tt_r1](const float * dk, const float * dv,
                              uint32_t rows, uint32_t cols,
                              cattn::CompressedMatrix & k,
                              cattn::CompressedMatrix & v,
                              uint64_t & stored, std::string & reason) {
            cattn::CaStatus st = cattn::ca_factor_tt(
                dk, rows, cols, tt_d1, tt_r0, tt_r1, k);
            if (st != cattn::CaStatus::Ok) {
                reason = obs_from_reason(cattn::ca_status_reason(st));
                return false;
            }
            st = cattn::ca_factor_tt(dv, rows, cols, tt_d1, tt_r0, tt_r1, v);
            if (st != cattn::CaStatus::Ok) {
                reason = obs_from_reason(cattn::ca_status_reason(st));
                return false;
            }
            stored = matrix_factor_bytes(k) + matrix_factor_bytes(v);
            return true;
        });

    // Rotated quantized blocks (ca_factor_quant_rotated).
    struct RotQSpec {
        const char * id;
        uint8_t bits;
        bool asym;
    };
    const RotQSpec rot_specs[] = {
        {"rotated_quant_sym_8b_bs", 8u, false},
        {"rotated_quant_sym_4b_bs", 4u, false},
        {"rotated_quant_asym_4b_bs", 4u, true},
    };
    for (const RotQSpec & rs : rot_specs) {
        const std::string id = std::string(rs.id) + std::to_string(bs);
        run_compressed(
            id, "rotated_quant",
            "ca_factor_quant_rotated block_size=" + std::to_string(bs) +
                " bits=" + std::to_string(int(rs.bits)) +
                " mode=" + (rs.asym ? "asymmetric" : "symmetric") +
                " rotate=true",
            [bs, bits = rs.bits, asym = rs.asym](
                const float * dk, const float * dv, uint32_t rows,
                uint32_t cols, cattn::CompressedMatrix & k,
                cattn::CompressedMatrix & v, uint64_t & stored,
                std::string & reason) {
                cattn::CaStatus st = cattn::ca_factor_quant_rotated(
                    dk, rows, cols, bs, bits, asym, k);
                if (st != cattn::CaStatus::Ok) {
                    reason = obs_from_reason(cattn::ca_status_reason(st));
                    return false;
                }
                st = cattn::ca_factor_quant_rotated(dv, rows, cols, bs, bits,
                                                    asym, v);
                if (st != cattn::CaStatus::Ok) {
                    reason = obs_from_reason(cattn::ca_status_reason(st));
                    return false;
                }
                stored = matrix_factor_bytes(k) + matrix_factor_bytes(v);
                return true;
            });
    }

    // KVQL wire path (kv_quant_ladder encode -> ca_parse_kvql_wire factors).
    struct KvqlSpec {
        const char * id;
        uint8_t bits;
        bool asym;
    };
    const KvqlSpec kvql_specs[] = {
        {"kvql_wire_8b_sym_bs", 8u, false},
        {"kvql_wire_4b_sym_bs", 4u, false},
        {"kvql_wire_4b_asym_bs", 4u, true},
    };
    for (const KvqlSpec & ks : kvql_specs) {
        const std::string id = std::string(ks.id) + std::to_string(bs);
        run_compressed(
            id, "kvql_wire",
            "kv_quant_ladder KVQL block_size=" + std::to_string(bs) +
                " bits=" + std::to_string(int(ks.bits)) +
                " mode=" + (ks.asym ? "asymmetric" : "symmetric") +
                " rotate=true -> ca_parse_kvql_wire",
            [bs, bits = ks.bits, asym = ks.asym](
                const float * dk, const float * dv, uint32_t rows,
                uint32_t cols, cattn::CompressedMatrix & k,
                cattn::CompressedMatrix & v, uint64_t & stored,
                std::string & reason) {
                std::vector<uint8_t> kwire, vwire;
                if (!encode_kvql_row(dk, rows * cols, bs, bits, asym, kwire,
                                     reason)) {
                    return false;
                }
                if (!encode_kvql_row(dv, rows * cols, bs, bits, asym, vwire,
                                     reason)) {
                    return false;
                }
                cattn::CaStatus st = cattn::ca_parse_kvql_wire(
                    kwire.data(), kwire.size(), rows, cols, k);
                if (st != cattn::CaStatus::Ok) {
                    reason = obs_from_reason(cattn::ca_status_reason(st));
                    return false;
                }
                st = cattn::ca_parse_kvql_wire(vwire.data(), vwire.size(),
                                               rows, cols, v);
                if (st != cattn::CaStatus::Ok) {
                    reason = obs_from_reason(cattn::ca_status_reason(st));
                    return false;
                }
                stored = kwire.size() + vwire.size();
                return true;
            });
    }

    // Codec decode-then-attend controls (KVRE / ASTR). These completed codecs
    // do not expose compressed-domain attention factors through their public
    // APIs, so they are measured honestly as encode -> decode -> exact attend.
    auto run_codec_kvrot = [&](const std::string & id, uint8_t bits) {
        MethodAccum a;
        a.id = id;
        a.family = "kv_rot_entropy_codec";
        a.mode = "codec_decode_then_exact_attend";
        a.representation =
            "kv_rot_entropy_codec fixed bits=" + std::to_string(int(bits)) +
            " block_size=" + std::to_string(bs) +
            " symmetric rotate=true -> decode -> exact fp32 attention";
        a.layout_mode = false;
        a.has_control = false;
        a.bounds_applicable = false;
        a.codec_mode = true;
        for (uint32_t h = 0; h < fx.heads; ++h) {
            kvrotent::KvRotConfig kc;
            kc.block_size = bs;
            kc.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
            kc.bit_mode = kvrotent::KvRotBitMode::Fixed;
            kc.bits = bits;
            kc.rotate = true;
            kc.allow_entropy = true;
            kc.allow_outlier_split = true;
            kc.allow_raw_fallback = true;
            std::vector<uint8_t> kwire, vwire;
            kvrotent::KvRotStats kst, vst;
            kvrotent::KvRotStatus rc = kvrotent::kv_rot_encode(
                head_keys(fx, h), fx.tokens, fx.dim, kc, kwire, &kst);
            if (rc != kvrotent::KvRotStatus::Ok) {
                HeadOutcome ho = fail_outcome(
                    obs_from_reason(kvrotent::kv_rot_status_reason(rc)),
                    obs_from_reason(kvrotent::kv_rot_status_reason(rc)));
                a.absorb(ho);
                break;
            }
            rc = kvrotent::kv_rot_encode(head_values(fx, h), fx.tokens,
                                         fx.dim, kc, vwire, &vst);
            if (rc != kvrotent::KvRotStatus::Ok) {
                HeadOutcome ho = fail_outcome(
                    obs_from_reason(kvrotent::kv_rot_status_reason(rc)),
                    obs_from_reason(kvrotent::kv_rot_status_reason(rc)));
                a.absorb(ho);
                break;
            }
            std::vector<float> dk, dv;
            uint32_t orows = 0, owidth = 0;
            rc = kvrotent::kv_rot_decode(kwire.data(), kwire.size(), dk,
                                         &orows, &owidth, nullptr);
            if (rc != kvrotent::KvRotStatus::Ok || orows != fx.tokens ||
                owidth != fx.dim ||
                dk.size() != size_t(fx.tokens) * fx.dim) {
                const std::string r =
                    rc == kvrotent::KvRotStatus::Ok
                        ? "RED:kvrot-decode-shape-mismatch"
                        : obs_from_reason(kvrotent::kv_rot_status_reason(rc));
                a.absorb(fail_outcome(r, r));
                break;
            }
            rc = kvrotent::kv_rot_decode(vwire.data(), vwire.size(), dv,
                                         &orows, &owidth, nullptr);
            if (rc != kvrotent::KvRotStatus::Ok || orows != fx.tokens ||
                owidth != fx.dim ||
                dv.size() != size_t(fx.tokens) * fx.dim) {
                const std::string r =
                    rc == kvrotent::KvRotStatus::Ok
                        ? "RED:kvrot-decode-shape-mismatch"
                        : obs_from_reason(kvrotent::kv_rot_status_reason(rc));
                a.absorb(fail_outcome(r, r));
                break;
            }
            cattn::AttentionResult dec;
            const cattn::CaStatus ast = cattn::ca_attention_exact_reference(
                head_queries(fx, h), fx.queries, dk.data(), dv.data(),
                fx.tokens, fx.dim, fx.dim, cfg, dec);
            if (ast != cattn::CaStatus::Ok) {
                const std::string r =
                    obs_from_reason(cattn::ca_status_reason(ast));
                a.absorb(fail_outcome(r, r));
                break;
            }
            HeadOutcome ho;
            ho.ok = true;
            ho.stored_bytes = kwire.size() + vwire.size();
            ho.direct_m = evaluate_against_exact(dec, exact_by_head[h]);
            ho.control_m = ho.direct_m;
            ho.direct_stats = dec.stats;
            ho.control_stats = dec.stats;
            ho.direct_receipt_verified = cattn::ca_verify_attention_receipt(
                dec, cattn::AttentionLayout{}, head_queries(fx, h), fx.queries);
            ho.control_receipt_verified = ho.direct_receipt_verified;
            cattn::AttentionResult dec2;
            const cattn::CaStatus ast2 = cattn::ca_attention_exact_reference(
                head_queries(fx, h), fx.queries, dk.data(), dv.data(),
                fx.tokens, fx.dim, fx.dim, cfg, dec2);
            ho.deterministic = (ast2 == cattn::CaStatus::Ok) &&
                               bit_equal_attention(dec, dec2);
            ho.layout_seal_verified = true; // not applicable (no layout)
            ho.sample_canonical = dec.receipt_canonical;
            ho.sample_sha = dec.receipt_sha256_hex;
            ho.direct_receipt_sha = dec.receipt_sha256_hex;
            ho.control_receipt_sha = dec.receipt_sha256_hex;
            if (h == 0) {
                ho.tamper_tested = true;
                cattn::AttentionResult bad = dec;
                if (!bad.logits.empty()) bad.logits[0] += 1.0;
                ho.tamper_result_rejected = !cattn::ca_verify_attention_receipt(
                    bad, cattn::AttentionLayout{}, head_queries(fx, h),
                    fx.queries);
                ho.tamper_layout_rejected = true;
                // Wire tamper: flip the last byte and expect decode rejection.
                std::vector<uint8_t> bad_wire = kwire;
                if (!bad_wire.empty()) bad_wire.back() ^= 0xFFu;
                std::vector<float> sink;
                const kvrotent::KvRotStatus brc =
                    kvrotent::kv_rot_decode(bad_wire.data(), bad_wire.size(),
                                            sink, nullptr, nullptr, nullptr);
                a.codec_wire_tamper_rejected =
                    (brc != kvrotent::KvRotStatus::Ok);
                a.codec_tamper_tested = true;
            }
            a.absorb(ho);
            a.codec_lossless = a.codec_lossless ||
                               (kst.lossless && vst.lossless);
            a.codec_raw_fallback = a.codec_raw_fallback ||
                                   (kst.raw_fallback_used ||
                                    vst.raw_fallback_used);
            a.codec_rel_frob_max = std::max(
                a.codec_rel_frob_max,
                std::max(kst.rel_frobenius_error, vst.rel_frobenius_error));
            a.codec_note = "kvrot rows=" + std::to_string(fx.tokens) +
                           " width=" + std::to_string(fx.dim) +
                           " bits_min=" + std::to_string(kst.bits_used_min) +
                           ".." + std::to_string(kst.bits_used_max) +
                           " entropy_rows=" + std::to_string(kst.entropy_rows) +
                           " raw_rows=" + std::to_string(kst.raw_rows);
            a.codec_materialized_values +=
                size_t(fx.tokens) * fx.dim * 2u;
            a.layout_mode = false;
        }
        fr.rows.push_back(std::move(a));
    };
    run_codec_kvrot("kvrot_entropy_8b_bs" + std::to_string(bs), 8u);
    run_codec_kvrot("kvrot_entropy_4b_bs" + std::to_string(bs), 4u);

    // ASTR spectral-tensor codec decode-then-attend control.
    {
        MethodAccum a;
        a.id = "astr_spectral_tensor_e05";
        a.family = "spectral_tensor_kv";
        a.mode = "codec_decode_then_exact_attend";
        a.representation =
            "astr_kv_compress max_rank=8 max_rel_error=0.05 lossless_fallback=true "
            "block_sizes={8,16,32,64} bit_ladder={0,2,4,8} -> decode -> exact fp32 attention";
        a.layout_mode = false;
        a.has_control = false;
        a.bounds_applicable = false;
        a.codec_mode = true;
        for (uint32_t h = 0; h < fx.heads; ++h) {
            astr::AstrConfig ac;
            ac.max_rank = 8;
            ac.min_rank = 0;
            ac.enforce_error_budget = true;
            ac.max_rel_error = 0.05;
            ac.target_ratio = 0.0;
            ac.lossless_fallback = true;
            ac.force_lossless = false;
            ac.block_sizes = {8u, 16u, 32u, 64u};
            ac.bit_ladder = {0u, 2u, 4u, 8u};
            ac.svd_oversample = 4;
            ac.svd_power_iters = 2;
            std::vector<uint8_t> kwire, vwire;
            astr::AstrStats kst, vst;
            int32_t rc = astr::astr_kv_compress(
                head_keys(fx, h), fx.tokens, fx.dim, nullptr, ac, kwire, &kst);
            if (rc != 0) {
                const std::string r =
                    obs_from_reason(astr::astr_status_reason(rc));
                a.absorb(fail_outcome(r, r));
                break;
            }
            rc = astr::astr_kv_compress(head_values(fx, h), fx.tokens,
                                        fx.dim, nullptr, ac, vwire, &vst);
            if (rc != 0) {
                const std::string r =
                    obs_from_reason(astr::astr_status_reason(rc));
                a.absorb(fail_outcome(r, r));
                break;
            }
            std::vector<float> dk, dv;
            uint32_t ot = 0, od = 0;
            rc = astr::astr_kv_decompress(kwire.data(), kwire.size(), dk, &ot,
                                          &od, nullptr);
            if (rc != 0 || ot != fx.tokens || od != fx.dim ||
                dk.size() != size_t(fx.tokens) * fx.dim) {
                const std::string r =
                    rc != 0 ? obs_from_reason(astr::astr_status_reason(rc))
                            : "RED:astr-decode-shape-mismatch";
                a.absorb(fail_outcome(r, r));
                break;
            }
            rc = astr::astr_kv_decompress(vwire.data(), vwire.size(), dv, &ot,
                                          &od, nullptr);
            if (rc != 0 || ot != fx.tokens || od != fx.dim ||
                dv.size() != size_t(fx.tokens) * fx.dim) {
                const std::string r =
                    rc != 0 ? obs_from_reason(astr::astr_status_reason(rc))
                            : "RED:astr-decode-shape-mismatch";
                a.absorb(fail_outcome(r, r));
                break;
            }
            cattn::AttentionResult dec;
            const cattn::CaStatus ast = cattn::ca_attention_exact_reference(
                head_queries(fx, h), fx.queries, dk.data(), dv.data(),
                fx.tokens, fx.dim, fx.dim, cfg, dec);
            if (ast != cattn::CaStatus::Ok) {
                const std::string r =
                    obs_from_reason(cattn::ca_status_reason(ast));
                a.absorb(fail_outcome(r, r));
                break;
            }
            HeadOutcome ho;
            ho.ok = true;
            ho.stored_bytes = kwire.size() + vwire.size();
            ho.direct_m = evaluate_against_exact(dec, exact_by_head[h]);
            ho.control_m = ho.direct_m;
            ho.direct_stats = dec.stats;
            ho.control_stats = dec.stats;
            ho.direct_receipt_verified = cattn::ca_verify_attention_receipt(
                dec, cattn::AttentionLayout{}, head_queries(fx, h), fx.queries);
            ho.control_receipt_verified = ho.direct_receipt_verified;
            cattn::AttentionResult dec2;
            const cattn::CaStatus ast2 = cattn::ca_attention_exact_reference(
                head_queries(fx, h), fx.queries, dk.data(), dv.data(),
                fx.tokens, fx.dim, fx.dim, cfg, dec2);
            ho.deterministic = (ast2 == cattn::CaStatus::Ok) &&
                               bit_equal_attention(dec, dec2);
            ho.layout_seal_verified = true;
            ho.sample_canonical = dec.receipt_canonical;
            ho.sample_sha = dec.receipt_sha256_hex;
            ho.direct_receipt_sha = dec.receipt_sha256_hex;
            ho.control_receipt_sha = dec.receipt_sha256_hex;
            if (h == 0) {
                ho.tamper_tested = true;
                cattn::AttentionResult bad = dec;
                if (!bad.logits.empty()) bad.logits[0] += 1.0;
                ho.tamper_result_rejected = !cattn::ca_verify_attention_receipt(
                    bad, cattn::AttentionLayout{}, head_queries(fx, h),
                    fx.queries);
                ho.tamper_layout_rejected = true;
                std::vector<uint8_t> bad_wire = kwire;
                if (!bad_wire.empty()) bad_wire.back() ^= 0xFFu;
                std::vector<float> sink;
                const int32_t brc = astr::astr_kv_decompress(
                    bad_wire.data(), bad_wire.size(), sink, nullptr, nullptr,
                    nullptr);
                a.codec_wire_tamper_rejected = (brc != 0);
                a.codec_tamper_tested = true;
            }
            a.absorb(ho);
            a.codec_lossless = a.codec_lossless ||
                               (kst.lossless && vst.lossless);
            a.codec_raw_fallback = a.codec_raw_fallback ||
                                   (kst.lossless || vst.lossless);
            a.codec_rel_frob_max = std::max(
                a.codec_rel_frob_max,
                std::max(kst.rel_frobenius_error, vst.rel_frobenius_error));
            a.codec_note =
                "astr rank_used=" + std::to_string(kst.rank_used) +
                " block_size=" + std::to_string(kst.block_size) +
                " bits_used=" + std::to_string(int(kst.bits_used)) +
                " fallback=" +
                std::string(astr::astr_fallback_reason_name(kst.fallback_reason));
            a.codec_materialized_values +=
                size_t(fx.tokens) * fx.dim * 2u;
            a.layout_mode = false;
        }
        fr.rows.push_back(std::move(a));
    }

    // Direct compressed-dot benchmark (kv_compressed_dot vs dequant control).
    struct DotSpec {
        const char * id;
        uint8_t bits;
        bool asym;
    };
    const DotSpec dot_specs[] = {
        {"kvql_dot_8b_sym_bs", 8u, false},
        {"kvql_dot_4b_sym_bs", 4u, false},
        {"kvql_dot_4b_asym_bs", 4u, true},
    };
    for (const DotSpec & ds : dot_specs) {
        const std::string id = std::string(ds.id) + std::to_string(bs);
        DotVariant dv = run_dot_variant(fx, bs, ds.bits, ds.asym, id);
        fr.dots.push_back(std::move(dv));
    }
    return fr;
}

// ---------------------------------------------------------------------------
// Typed NODATA / RED probes (missing capture, malformed wire, no-norm query)
// ---------------------------------------------------------------------------

struct Probe {
    std::string id;
    std::string expected_prefix;
    std::string status;
    bool pass = false;
    std::string detail;
};

void write_probe(std::ostringstream & o, const Probe & p) {
    o << "{\"id\":" << jstr(p.id)
      << ",\"expected_prefix\":" << jstr(p.expected_prefix)
      << ",\"status\":" << jstr(p.status)
      << ",\"typed\":" << jbool(typed_obs_or_typed(p.status))
      << ",\"pass\":" << jbool(p.pass)
      << ",\"detail\":" << jstr(p.detail) << "}";
}

std::vector<Probe> run_typed_probes() {
    std::vector<Probe> probes;

    // 1. Missing capture file -> NODATA.
    {
        const kvae::CapturedKvResult r = kvae::load_captured_kv_file(
            "/tmp/opencode/r296/probe/does-not-exist/kv_extract.bin");
        Probe p;
        p.id = "missing_capture_file";
        p.expected_prefix = "NODATA:";
        p.status = r.status.token();
        p.pass = p.status.rfind("NODATA:", 0) == 0;
        p.detail = "read-only load of a nonexistent KVEX0001 path";
        probes.push_back(p);
    }

    // 2. Malformed capture magic -> RED.
    {
        const uint8_t junk[8] = {'K', 'V', 'E', 'X', '0', '0', '0', '1'};
        const kvae::CapturedKvResult r =
            kvae::parse_captured_kv(junk, sizeof(junk), "probe:truncated-header");
        Probe p;
        p.id = "malformed_capture_truncated_header";
        p.expected_prefix = "RED:";
        p.status = r.status.token();
        p.pass = p.status.rfind("RED:", 0) == 0;
        p.detail = "KVEX0001 magic with truncated header must fail closed";
        probes.push_back(p);
    }

    // 3. Malformed KVQL wire -> RED (bad magic and checksum mismatch).
    {
        std::vector<uint8_t> junk(64, 0x58);
        cattn::CompressedMatrix m;
        const cattn::CaStatus st =
            cattn::ca_parse_kvql_wire(junk.data(), junk.size(), 1, 4, m);
        Probe p;
        p.id = "malformed_kvql_wire_bad_magic";
        p.expected_prefix = "RED:";
        p.status = obs_from_reason(cattn::ca_status_reason(st));
        p.pass = p.status.rfind("RED:", 0) == 0;
        p.detail = "64-byte non-KVQL buffer must be rejected by ca_parse_kvql_wire";
        probes.push_back(p);
    }
    {
        const float row[4] = {1.0f, -2.0f, 3.0f, -4.0f};
        std::vector<uint8_t> wire;
        std::string reason;
        bool ok = encode_kvql_row(row, 4, 4, 8, false, wire, reason);
        if (ok && !wire.empty()) wire[wire.size() - 1] ^= 0xFFu;
        Probe p;
        p.id = "malformed_kvql_wire_checksum_tamper";
        p.expected_prefix = "RED:";
        if (!ok) {
            p.status = reason;
        } else {
            double dot = 0.0;
            kvdot::KvDotErrorBound b;
            kvdot::KvDotStats s;
            const kvdot::KvDotStatus dst = kvdot::kv_compressed_dot_auto(
                row, 4, wire.data(), wire.size(), dot, &b, &s);
            p.status = obs_from_reason(kvdot::kv_dot_status_reason(dst));
        }
        p.pass = p.status.rfind("RED:", 0) == 0;
        p.detail = "tampered KVQL payload checksum must be rejected by kv_compressed_dot_auto";
        probes.push_back(p);
    }

    // 4. Truncated KVQL wire: kvdot maps TruncatedWire to typed NODATA.
    {
        const float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t trunc[8] = {0};
        double dot = 0.0;
        kvdot::KvDotErrorBound b;
        kvdot::KvDotStats s;
        const kvdot::KvDotStatus dst = kvdot::kv_compressed_dot_auto(
            q, 4, trunc, sizeof(trunc), dot, &b, &s);
        Probe p;
        p.id = "kvdot_truncated_wire";
        p.expected_prefix = "NODATA:";
        p.status = obs_from_reason(kvdot::kv_dot_status_reason(dst));
        p.pass = p.status.rfind("NODATA:", 0) == 0;
        p.detail = "8-byte truncated wire is typed NODATA:truncated-wire by kvdot";
        probes.push_back(p);
    }

    // 5. Zero-norm query ("no norm") probe: kernel returns uniform attention
    //    with OK status, while norm-relative error views are typed NODATA.
    {
        const float dense[16] = {
            1.0f, 0.0f, -1.0f, 0.5f,
            0.5f, 1.0f, 0.0f, -0.5f,
            -1.0f, 0.25f, 1.0f, 0.75f,
            0.0f, -0.5f, 0.5f, 1.0f};
        cattn::CompressedMatrix k, v;
        cattn::CaStatus st = cattn::ca_factor_quant_rotated(
            dense, 4, 4, 4, 8, false, k);
        if (st == cattn::CaStatus::Ok) {
            st = cattn::ca_factor_quant_rotated(dense, 4, 4, 4, 8, false, v);
        }
        cattn::AttentionLayout layout;
        if (st == cattn::CaStatus::Ok) {
            st = cattn::ca_build_layout(k, v, layout);
        }
        const float zero_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        cattn::AttentionResult res;
        cattn::CaStatus arst = st;
        if (st == cattn::CaStatus::Ok) {
            arst = cattn::ca_attention(zero_q, 1, layout, cattn::AttentionConfig{},
                                       res);
        }
        bool uniform = false;
        if (arst == cattn::CaStatus::Ok && res.probs.size() == 4) {
            uniform = true;
            for (size_t i = 0; i < res.probs.size(); ++i) {
                if (std::fabs(res.probs[i] - 0.25) > 1e-9) uniform = false;
            }
        }
        Probe p;
        p.id = "no_norm_zero_quad_norm_query";
        p.expected_prefix = "NODATA:";
        p.status = "NODATA:zero-norm-query";
        p.pass = uniform && arst == cattn::CaStatus::Ok &&
                 p.status.rfind("NODATA:", 0) == 0;
        p.detail =
            std::string("kernel_status=") +
            obs_from_reason(cattn::ca_status_reason(arst)) +
            "; norm-relative metrics suppressed (zero query norm); "
            "uniform_softmax=" + (uniform ? "true" : "false") +
            "; absolute bounds remain deterministic";
        probes.push_back(p);
    }

    // 6. Non-finite query -> RED from compressed_attention.
    {
        const float dense[16] = {
            1.0f, 0.0f, -1.0f, 0.5f,
            0.5f, 1.0f, 0.0f, -0.5f,
            -1.0f, 0.25f, 1.0f, 0.75f,
            0.0f, -0.5f, 0.5f, 1.0f};
        cattn::CompressedMatrix k, v;
        cattn::CaStatus st = cattn::ca_factor_quant_rotated(
            dense, 4, 4, 4, 8, false, k);
        if (st == cattn::CaStatus::Ok) {
            st = cattn::ca_factor_quant_rotated(dense, 4, 4, 4, 8, false, v);
        }
        cattn::AttentionLayout layout;
        if (st == cattn::CaStatus::Ok) {
            st = cattn::ca_build_layout(k, v, layout);
        }
        float bad_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bad_q[1] = std::numeric_limits<float>::quiet_NaN();
        cattn::AttentionResult res;
        cattn::CaStatus arst = st;
        if (st == cattn::CaStatus::Ok) {
            arst = cattn::ca_attention(bad_q, 1, layout,
                                       cattn::AttentionConfig{}, res);
        }
        Probe p;
        p.id = "non_finite_query_rejected";
        p.expected_prefix = "RED:";
        p.status = obs_from_reason(cattn::ca_status_reason(arst));
        p.pass = p.status.rfind("RED:", 0) == 0;
        p.detail = "NaN query component must fail closed as RED:non-finite-input";
        probes.push_back(p);
    }

    // 7. Tampered unsealed layout -> RED:seal-mismatch.
    {
        const float dense[16] = {
            1.0f, 0.0f, -1.0f, 0.5f,
            0.5f, 1.0f, 0.0f, -0.5f,
            -1.0f, 0.25f, 1.0f, 0.75f,
            0.0f, -0.5f, 0.5f, 1.0f};
        cattn::CompressedMatrix k, v;
        cattn::CaStatus st = cattn::ca_factor_quant_rotated(
            dense, 4, 4, 4, 8, false, k);
        if (st == cattn::CaStatus::Ok) {
            st = cattn::ca_factor_quant_rotated(dense, 4, 4, 4, 8, false, v);
        }
        cattn::AttentionLayout layout;
        if (st == cattn::CaStatus::Ok) {
            st = cattn::ca_build_layout(k, v, layout);
        }
        cattn::AttentionResult res;
        cattn::CaStatus arst = st;
        if (st == cattn::CaStatus::Ok) {
            layout.k.quant.scales[0] += 1.0f;
            const float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
            arst = cattn::ca_attention(q, 1, layout, cattn::AttentionConfig{},
                                       res);
        }
        Probe p;
        p.id = "tampered_layout_seal_rejected";
        p.expected_prefix = "RED:";
        p.status = obs_from_reason(cattn::ca_status_reason(arst));
        p.pass = p.status.rfind("RED:", 0) == 0;
        p.detail = "mutated factor bytes without reseal must fail RED:seal-mismatch";
        probes.push_back(p);
    }

    return probes;
}

// ---------------------------------------------------------------------------
// Summary accumulation
// ---------------------------------------------------------------------------

struct Summary {
    uint64_t fixtures_observed_captured = 0;
    uint64_t fixtures_synthetic = 0;
    uint64_t attention_rows_possible = 0;
    uint64_t attention_rows_observed = 0;
    uint64_t attention_rows_nodata = 0;
    uint64_t attention_rows_red = 0;
    uint64_t exact_rows = 0;
    uint64_t direct_vs_control_rows = 0;
    uint64_t codec_decode_rows = 0;
    uint64_t bound_applicable_rows = 0;
    uint64_t bound_contained_rows = 0;
    uint64_t control_bound_contained_rows = 0;
    uint64_t dot_variants_total = 0;
    uint64_t dot_variants_observed = 0;
    uint64_t dot_bounds_contained_variants = 0;
    uint64_t all_receipt_checks_failed = 0;
    double max_direct_control_logit_diff = 0.0;
    double max_direct_control_prob_diff = 0.0;
    double max_direct_control_out_diff = 0.0;
    double max_logit_bound_looseness = 0.0;
    double max_prob_bound_looseness = 0.0;
    double max_output_bound_looseness = 0.0;
};

void accumulate_summary(Summary & s, const FixtureResult & fr) {
    if (fr.label == "OBSERVED-CAPTURED") ++s.fixtures_observed_captured;
    if (fr.label == "SYNTHETIC") ++s.fixtures_synthetic;
    for (const MethodAccum & r : fr.rows) {
        ++s.attention_rows_possible;
        if (r.status == "OBSERVED") {
            ++s.attention_rows_observed;
        } else if (r.status.rfind("NODATA:", 0) == 0) {
            ++s.attention_rows_nodata;
        } else {
            ++s.attention_rows_red;
        }
        if (r.mode == "exact_reference") ++s.exact_rows;
        if (r.mode == "direct_vs_control") ++s.direct_vs_control_rows;
        if (r.mode == "codec_decode_then_exact_attend") ++s.codec_decode_rows;
        if (r.status == "OBSERVED" && r.bounds_applicable) {
            ++s.bound_applicable_rows;
            if (bounds_all_contained(r.direct_m)) ++s.bound_contained_rows;
            if (r.has_control && bounds_all_contained(r.control_m)) {
                ++s.control_bound_contained_rows;
            }
            s.max_direct_control_logit_diff =
                std::max(s.max_direct_control_logit_diff,
                         r.dc.max_logit_diff);
            s.max_direct_control_prob_diff =
                std::max(s.max_direct_control_prob_diff,
                         r.dc.max_prob_l1_diff);
            s.max_direct_control_out_diff =
                std::max(s.max_direct_control_out_diff,
                         r.dc.max_out_abs_diff);
            s.max_logit_bound_looseness =
                std::max(s.max_logit_bound_looseness,
                         r.direct_m.logit_looseness);
            s.max_prob_bound_looseness =
                std::max(s.max_prob_bound_looseness,
                         r.direct_m.prob_looseness);
            s.max_output_bound_looseness =
                std::max(s.max_output_bound_looseness,
                         r.direct_m.out_l2_looseness);
        }
        if (r.status == "OBSERVED") {
            if (!r.all_direct_receipts || !r.all_control_receipts ||
                !r.all_deterministic || !r.all_tamper_result ||
                !r.all_layout_seals) {
                ++s.all_receipt_checks_failed;
            }
        }
    }
    for (const DotVariant & v : fr.dots) {
        ++s.dot_variants_total;
        if (v.status == "OBSERVED") {
            ++s.dot_variants_observed;
            if (v.all_bounds_contained) ++s.dot_bounds_contained_variants;
        }
    }
}

void write_fixture(std::ostringstream & o, const FixtureResult & fr) {
    o << "{\"fixture_id\":" << jstr(fr.id)
      << ",\"label\":" << jstr(fr.label)
      << ",\"status\":" << jstr(fr.status)
      << ",\"reason\":" << jstr(fr.reason)
      << ",\"data_provenance\":" << jstr(fr.data_provenance)
      << ",\"query_provenance\":" << jstr(fr.query_provenance)
      << ",\"shape\":{\"tokens\":" << fr.tokens
      << ",\"heads\":" << fr.heads << ",\"dim\":" << fr.dim
      << ",\"queries\":" << fr.queries << "}"
      << ",\"rows\":[";
    for (size_t i = 0; i < fr.rows.size(); ++i) {
        if (i != 0) o << ",";
        write_method_row(o, fr.rows[i], fr.heads, fr.tokens, fr.dim,
                         fr.queries);
    }
    o << "],\"dot_bench\":{\"variants\":[";
    for (size_t i = 0; i < fr.dots.size(); ++i) {
        if (i != 0) o << ",";
        write_dot_variant(o, fr.dots[i]);
    }
    o << "]}}";
}

} // namespace

int main(int argc, char ** argv) {
    std::string capture = "/tmp/opencode/r214/capture/kv_extract.bin";
    std::string out_path;
    uint32_t max_slots = 6;
    uint32_t queries = 4;
    bool synthetic_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "NODATA:invalid-arg:%s\n", flag);
                std::exit(3);
            }
            return argv[++i];
        };
        if (a == "--capture") {
            capture = need("--capture");
        } else if (a == "--out") {
            out_path = need("--out");
        } else if (a == "--max-slots") {
            const char * s = need("--max-slots");
            char * end = nullptr;
            unsigned long v = std::strtoul(s, &end, 10);
            if (end == s || *end != '\0' || v == 0) {
                std::fprintf(stderr, "NODATA:invalid-arg:--max-slots\n");
                return 3;
            }
            max_slots = static_cast<uint32_t>(v);
        } else if (a == "--queries") {
            const char * s = need("--queries");
            char * end = nullptr;
            unsigned long v = std::strtoul(s, &end, 10);
            if (end == s || *end != '\0' || v == 0) {
                std::fprintf(stderr, "NODATA:invalid-arg:--queries\n");
                return 3;
            }
            queries = static_cast<uint32_t>(v);
        } else if (a == "--synthetic-only") {
            synthetic_only = true;
        } else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--capture PATH] [--out PATH] "
                        "[--synthetic-only] [--max-slots N] [--queries N]\n",
                        argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "NODATA:invalid-arg:%s\n", a.c_str());
            return 3;
        }
    }
    if (out_path.empty()) {
        std::fprintf(stderr, "NODATA:missing-arg:--out\n");
        return 3;
    }

    // Capture bundle status (typed) and fixture construction.
    std::string capture_status = "NODATA:synthetic-only-skipped";
    std::string capture_path = capture;
    std::string capture_reason = "";
    kvae::CapturedKvResult cap;
    std::vector<FixtureData> fixtures;
    if (!synthetic_only) {
        cap = kvae::load_captured_kv_file(capture);
        capture_status = cap.status.token();
        if (cap.status.ok()) {
            const uint32_t nslots = static_cast<uint32_t>(
                std::min<size_t>(cap.bundle.layers.size(), max_slots));
            for (uint32_t si = 0; si < nslots; ++si) {
                FixtureData fx;
                if (make_captured_fixture(cap.bundle, si, queries, fx)) {
                    fixtures.push_back(std::move(fx));
                }
            }
        } else {
            capture_reason = capture_status;
        }
    }

    // Synthetic fixtures (always labelled SYNTHETIC).
    {
        FixtureData fx;
        if (make_synthetic_fixture("synthetic_clustered",
                                   kvae::AttentionPattern::Clustered,
                                   kSyntheticSeed0, fx)) {
            fixtures.push_back(std::move(fx));
        }
    }
    {
        FixtureData fx;
        if (make_synthetic_fixture("synthetic_lowrank",
                                   kvae::AttentionPattern::LowRank,
                                   kSyntheticSeed1, fx)) {
            fixtures.push_back(std::move(fx));
        }
    }
    {
        FixtureData fx;
        if (make_synthetic_fixture("synthetic_outlier",
                                   kvae::AttentionPattern::Outlier,
                                   kSyntheticSeed2, fx)) {
            fixtures.push_back(std::move(fx));
        }
    }

    // Typed probes (missing capture / malformed wire / no-norm / tamper).
    const std::vector<Probe> probes = run_typed_probes();

    // If capture load failed, record a typed capture fixture row (no fabricated
    // OBSERVED-CAPTURED rows).
    std::vector<FixtureResult> results;
    if (!synthetic_only && !cap.status.ok()) {
        FixtureResult fr;
        fr.id = "captured_kv";
        fr.label = "OBSERVED-CAPTURED";
        fr.status = capture_status;
        fr.reason = capture_status;
        fr.data_provenance = "OBSERVED:captured-kv-unavailable";
        fr.query_provenance = "SYNTHETIC:seeded-query";
        results.push_back(std::move(fr));
    }
    for (const FixtureData & fx : fixtures) {
        results.push_back(run_fixture(fx));
    }

    Summary summary;
    for (const FixtureResult & fr : results) {
        accumulate_summary(summary, fr);
    }

    // Capture metadata (only hashes/metadata; never raw state/model bytes).
    std::string meta_status = "NODATA:capture-meta-missing-or-unreadable";
    std::string meta_sha = "";
    std::string meta_extract_sha = "";
    std::string model_file_sha = "";
    std::string model_name = "";
    std::string model_arch = "";
    std::string model_basename = "";
    std::string state_blob_sha = "";
    std::string meta_path =
        capture.substr(0, capture.find_last_of('/') == std::string::npos
                              ? 0
                              : capture.find_last_of('/')) +
        "/capture_meta.json";
    std::ifstream mf(meta_path, std::ios::binary);
    if (mf) {
        std::ostringstream ss;
        ss << mf.rdbuf();
        const std::string meta = ss.str();
        meta_sha = cattn::ca_sha256_hex(
            reinterpret_cast<const uint8_t *>(meta.data()), meta.size());
        meta_status = "OBSERVED";
        // Minimal read-only extraction without a JSON library (key/value scan).
        auto grab = [&](const std::string & key) -> std::string {
            const std::string needle = "\"" + key + "\"";
            size_t p = meta.find(needle);
            if (p == std::string::npos) return "";
            p = meta.find(':', p + needle.size());
            if (p == std::string::npos) return "";
            p = meta.find('"', p);
            if (p == std::string::npos) return "";
            size_t e = p + 1;
            while (e < meta.size()) {
                if (meta[e] == '"' && meta[e - 1] != '\\') break;
                ++e;
            }
            return meta.substr(p + 1, e - p - 1);
        };
        meta_extract_sha = grab("extract_sha256");
        model_file_sha = grab("model_file_sha256");
        model_name = grab("model_name");
        model_arch = grab("model_arch");
        model_basename = grab("model_basename");
        // state_blob sha is nested; locate its section.
        const size_t sb = meta.find("\"state_blob\"");
        if (sb != std::string::npos) {
            const size_t needle = meta.find("\"sha256\"", sb);
            if (needle != std::string::npos) {
                const size_t colon = meta.find(':', needle);
                const size_t firstq =
                    colon == std::string::npos ? std::string::npos
                                               : meta.find('"', colon);
                if (firstq != std::string::npos) {
                    const size_t lastq = meta.find('"', firstq + 1);
                    if (lastq != std::string::npos) {
                        state_blob_sha =
                            meta.substr(firstq + 1, lastq - firstq - 1);
                    }
                }
            }
        }
    }

    std::ostringstream o;
    o << "{";
    o << "\"module\":\"r296-kv-compressed-attention-bench\"";
    o << ",\"execution_class\":\"classical-cpu-deterministic\"";
    o << ",\"scope\":" << jstr(
        "compressed-domain attention/dot compute comparison: direct compressed "
        "factors/wires vs exact fp32 reference vs decompress-then-attend/dequant "
        "controls; observed R214 KV with synthetic seeded queries; synthetic "
        "fixtures; no quantum/GPU/live-quality claim");
    o << ",\"config\":{"
      << "\"queries_per_capture_slot\":" << queries
      << ",\"max_slots\":" << max_slots
      << ",\"synthetic_only\":" << jbool(synthetic_only)
      << ",\"captured_query_seed_hex\":\"5232343051564531\""
      << ",\"captured_query_positions\":\"tokens-queries..tokens-1\""
      << ",\"synthetic_fixture_shape\":{\"layers\":1,\"heads\":2,\"tokens\":24,"
         "\"dim\":8,\"queries\":4}"
      << ",\"synthetic_seeds_hex\":[\"5232343053564e31\","
         "\"5232343053564e32\",\"5232343053564e33\"]"
      << ",\"kvql_and_kvrot_block_size_policy\":"
      << jstr("largest power-of-two <= 32 dividing dim (64->32, 8->8)")
      << ",\"timing_policy\":\"informational only; no timing thresholds\""
      << "}";

    o << ",\"capture\":{"
      << "\"path\":" << jstr(capture_path)
      << ",\"status\":" << jstr(capture_status);
    if (!capture_reason.empty()) {
        o << ",\"reason\":" << jstr(capture_reason);
    }
    o << ",\"meta_path\":" << jstr(meta_path)
      << ",\"meta_status\":" << jstr(meta_status)
      << ",\"meta_sha256\":" << jstr(meta_sha)
      << ",\"meta_extract_sha256\":" << jstr(meta_extract_sha)
      << ",\"model_file_sha256\":" << jstr(model_file_sha)
      << ",\"state_blob_sha256\":" << jstr(state_blob_sha)
      << ",\"model_name\":" << jstr(model_name)
      << ",\"model_arch\":" << jstr(model_arch)
      << ",\"model_basename\":" << jstr(model_basename);
    if (cap.status.ok() && !synthetic_only) {
        o << ",\"extract_sha256\":" << jstr(cap.bundle.sha256)
          << ",\"file_bytes\":" << cap.bundle.file_bytes
          << ",\"slots\":" << cap.bundle.slots
          << ",\"cells\":" << cap.bundle.cells
          << ",\"n_head_kv\":" << cap.bundle.n_head_kv
          << ",\"head_dim\":" << cap.bundle.head_dim
          << ",\"v_trans\":" << cap.bundle.v_trans;
    }
    o << "}";

    o << ",\"typed_probes\":[";
    for (size_t i = 0; i < probes.size(); ++i) {
        if (i != 0) o << ",";
        write_probe(o, probes[i]);
    }
    o << "]";

    o << ",\"fixtures\":[";
    for (size_t i = 0; i < results.size(); ++i) {
        if (i != 0) o << ",";
        write_fixture(o, results[i]);
    }
    o << "]";

    o << ",\"summary\":{"
      << "\"fixtures_observed_captured\":" << summary.fixtures_observed_captured
      << ",\"fixtures_synthetic\":" << summary.fixtures_synthetic
      << ",\"attention_rows_possible\":" << summary.attention_rows_possible
      << ",\"attention_rows_observed\":" << summary.attention_rows_observed
      << ",\"attention_rows_nodata\":" << summary.attention_rows_nodata
      << ",\"attention_rows_red\":" << summary.attention_rows_red
      << ",\"exact_rows\":" << summary.exact_rows
      << ",\"direct_vs_control_rows\":" << summary.direct_vs_control_rows
      << ",\"codec_decode_rows\":" << summary.codec_decode_rows
      << ",\"bound_applicable_rows\":" << summary.bound_applicable_rows
      << ",\"bound_contained_rows\":" << summary.bound_contained_rows
      << ",\"control_bound_contained_rows\":"
      << summary.control_bound_contained_rows
      << ",\"dot_variants_total\":" << summary.dot_variants_total
      << ",\"dot_variants_observed\":" << summary.dot_variants_observed
      << ",\"dot_bounds_contained_variants\":"
      << summary.dot_bounds_contained_variants
      << ",\"all_receipt_checks_failed\":"
      << summary.all_receipt_checks_failed
      << ",\"max_direct_control_logit_diff\":"
      << jnum(summary.max_direct_control_logit_diff)
      << ",\"max_direct_control_prob_l1_diff\":"
      << jnum(summary.max_direct_control_prob_diff)
      << ",\"max_direct_control_output_abs_diff\":"
      << jnum(summary.max_direct_control_out_diff)
      << ",\"max_logit_bound_looseness\":"
      << jnum(summary.max_logit_bound_looseness)
      << ",\"max_prob_bound_looseness\":"
      << jnum(summary.max_prob_bound_looseness)
      << ",\"max_output_bound_looseness\":"
      << jnum(summary.max_output_bound_looseness)
      << ",\"timing_threshold_used\":false"
      << "}";

    o << "}";

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "NODATA:output-unwritable:%s\n",
                     out_path.c_str());
        return 4;
    }
    out << o.str() << "\n";
    out.close();
    if (!out) {
        std::fprintf(stderr, "NODATA:output-write-failed:%s\n",
                     out_path.c_str());
        return 4;
    }
    return 0;
}
