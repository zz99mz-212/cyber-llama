// Standalone C++17 unit suite for the clean-room composed KV compression stack.
//
// ALL FIXTURES ARE SYNTHETIC. The stack and composed codecs are classical CPU
// code only (no quantum algorithm, no quantum speedup, no hardware claim).
// Zero external test-framework dependencies. Label: SYNTHETIC / CLASSICAL CPU /
// NO-QUANTUM.

#include "cyber_llama/kv_compression_stack.hpp"

#include "cyber_llama/kv_entropy_codec.hpp"
#include "cyber_llama/kv_error_compensation.hpp"
#include "cyber_llama/kv_head_sharing.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uni(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) *
                         (1.0 / 9007199254740992.0);
        return static_cast<float>(static_cast<double>(lo) +
                                  static_cast<double>(hi - lo) * u);
    }
};

double rel_error(const std::vector<float> & ref,
                 const std::vector<float> & got) {
    if (ref.size() != got.size() || ref.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(got[i]);
        const double d = a - b;
        se += d * d;
        sr += a * a;
    }
    if (sr == 0.0) return se == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return std::sqrt(se / sr);
}

bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(),
                                     a.size() * sizeof(float)) == 0);
}

bool contains(const std::string & haystack, const char * needle) {
    return haystack.find(needle) != std::string::npos;
}

std::vector<float> make_lowrank_sparse(uint32_t T, uint32_t D) {
    Rng rng(0x123456789ABCDEFULL);
    const uint32_t r = 3;
    std::vector<float> L(static_cast<size_t>(T) * r);
    std::vector<float> R(static_cast<size_t>(r) * D);
    for (float & x : L) x = rng.uni(-1.0f, 1.0f);
    for (float & x : R) x = rng.uni(-1.0f, 1.0f);
    const float amps[3] = {6.0f, 4.0f, 2.5f};
    std::vector<float> A(static_cast<size_t>(T) * D, 0.0f);
    for (uint32_t i = 0; i < T; ++i) {
        for (uint32_t j = 0; j < D; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < r; ++k) {
                s += static_cast<double>(L[i * r + k]) * amps[k] *
                     static_cast<double>(R[k * D + j]);
            }
            A[i * D + j] = static_cast<float>(s);
        }
        for (int k = 0; k < 4; ++k) {
            const uint32_t j = (i * 13u + 7u + static_cast<uint32_t>(k) * 17u) % D;
            A[i * D + j] += rng.uni(-1.2f, 1.2f);
        }
    }
    return A;
}

std::vector<float> make_small_structured(uint32_t T, uint32_t D) {
    Rng rng(0x00C0FFEE1234567ULL);
    const uint32_t r = 2;
    std::vector<float> L(static_cast<size_t>(T) * r);
    std::vector<float> R(static_cast<size_t>(r) * D);
    for (float & x : L) x = rng.uni(-1.0f, 1.0f);
    for (float & x : R) x = rng.uni(-1.0f, 1.0f);
    std::vector<float> A(static_cast<size_t>(T) * D, 0.0f);
    for (uint32_t i = 0; i < T; ++i) {
        for (uint32_t j = 0; j < D; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < r; ++k) {
                s += static_cast<double>(L[i * r + k]) * (5.0 - 1.5 * k) *
                     static_cast<double>(R[k * D + j]);
            }
            A[i * D + j] = static_cast<float>(
                    s + 0.03 * static_cast<double>(rng.uni(-1.0f, 1.0f)));
        }
        const uint32_t j = (i * 5u + 1u) % D;
        A[i * D + j] += rng.uni(-0.8f, 0.8f);
    }
    return A;
}

std::vector<float> make_random(uint32_t T, uint32_t D, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> A(static_cast<size_t>(T) * D);
    for (float & x : A) x = rng.uni(-1.0f, 1.0f);
    return A;
}

struct Encoded {
    cyber_llama::kvstack::StackStatus status =
            cyber_llama::kvstack::StackStatus::InvalidArgument;
    std::vector<uint8_t> wire;
    cyber_llama::kvstack::StackStats stats;
};

Encoded compress_block(const std::vector<float> & block, uint32_t T, uint32_t D,
                       const cyber_llama::kvstack::StackConfig & cfg) {
    Encoded e;
    e.status = cyber_llama::kvstack::kv_stack_compress(
            block.data(), T, D, cfg, e.wire, &e.stats);
    return e;
}

cyber_llama::kvstack::StackStatus decode_block(
        const std::vector<uint8_t> & wire, std::vector<float> & out,
        uint32_t * T = nullptr, uint32_t * D = nullptr,
        cyber_llama::kvstack::StackStats * stats = nullptr) {
    return cyber_llama::kvstack::kv_stack_decompress(
            wire.empty() ? nullptr : wire.data(), wire.size(), out, T, D, stats);
}

// Test-side reseal helper for constructing guarded/forged test vectors only.
void write_u64_le(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}
uint32_t read_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t read_u64_le(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

bool reseal(std::vector<uint8_t> & w) {
    if (w.size() < cyber_llama::kvstack::kStackHeaderBytes) return false;
    const uint32_t meta_len = read_u32_le(w.data() + 20);
    if (static_cast<uint64_t>(cyber_llama::kvstack::kStackHeaderBytes) +
                meta_len > w.size()) {
        return false;
    }
    std::vector<uint8_t> buf;
    buf.reserve(w.size() - 40);
    buf.insert(buf.end(), w.begin(), w.begin() + 48);
    buf.insert(buf.end(), w.begin() + 56, w.begin() + 64);
    buf.insert(buf.end(), w.begin() + 96, w.begin() + 128);
    buf.insert(buf.end(), w.begin() + 128,
               w.begin() + 128 + static_cast<long>(meta_len));
    buf.insert(buf.end(),
               w.begin() + 128 + static_cast<long>(meta_len), w.end());
    const uint64_t csum = cyber_llama::kvstack::stack_fnv1a64(
            buf.empty() ? nullptr : buf.data(), buf.size());
    uint8_t sha[32] = {};
    cyber_llama::kvstack::stack_sha256(
            buf.empty() ? nullptr : buf.data(), buf.size(), sha);
    write_u64_le(w.data() + 48, csum);
    std::memcpy(w.data() + 64, sha, 32);
    return true;
}

struct BaselinePoint {
    uint64_t bytes = 0;
    double error = std::numeric_limits<double>::infinity();
    bool ok = false;
    std::string name;
};

BaselinePoint direct_astr(const std::vector<float> & block, uint32_t T, uint32_t D,
                          double max_rel_error, const char * name) {
    using namespace cyber_llama;
    BaselinePoint p;
    p.name = name;
    astr::AstrConfig ac;
    ac.max_rank = 8;
    ac.min_rank = 0;
    ac.enforce_error_budget = true;
    ac.max_rel_error = max_rel_error;
    ac.lossless_fallback = false;
    ac.lossless_on_outlier_or_high_entropy = false;
    ac.bit_ladder = {0u, 2u, 4u, 8u};
    ac.block_sizes = {16u, 32u, 64u};
    if (!astr::astr_config_valid(ac)) return p;
    std::vector<uint8_t> w;
    astr::AstrStats st;
    const int32_t rc = astr::astr_kv_compress(block.data(), T, D, nullptr, ac, w, &st);
    if (rc != static_cast<int32_t>(astr::AstrStatus::Ok)) return p;
    std::vector<float> rec;
    uint32_t rt = 0, rd = 0;
    if (astr::astr_kv_decompress(w.data(), w.size(), rec, &rt, &rd, nullptr) !=
        static_cast<int32_t>(astr::AstrStatus::Ok)) {
        return p;
    }
    if (rt != T || rd != D || rec.size() != block.size()) return p;
    p.bytes = w.size();
    p.error = rel_error(block, rec);
    p.ok = std::isfinite(p.error);
    return p;
}

std::vector<BaselinePoint> kvql_points(const std::vector<float> & block,
                                       uint32_t T, uint32_t D) {
    using namespace cyber_llama;
    std::vector<BaselinePoint> pts;
    const uint8_t bits_list[] = {2u, 4u, 8u, 12u, 16u};
    const uint32_t bs_list[] = {32u, 64u};
    for (uint32_t bs : bs_list) {
        for (uint8_t bits : bits_list) {
            kvquant::KvQuantConfig qc;
            qc.block_size = bs;
            qc.bits = bits;
            qc.mode = kvquant::KvQuantMode::Symmetric;
            qc.rotate = (bs % 2u == 0u);
            qc.lossless_raw = false;
            if (!kvquant::kv_quant_config_valid(qc)) continue;
            std::vector<uint8_t> w;
            kvquant::KvQuantStats st;
            if (kvquant::kv_quant_encode(block.data(), block.size(), qc, w, &st) !=
                kvquant::KvQuantStatus::Ok) {
                continue;
            }
            std::vector<float> rec;
            if (kvquant::kv_quant_decode(w.data(), w.size(), rec, nullptr) !=
                kvquant::KvQuantStatus::Ok) {
                continue;
            }
            BaselinePoint p;
            p.bytes = w.size();
            p.error = rel_error(block, rec);
            p.ok = std::isfinite(p.error);
            p.name = "kvql_b" + std::to_string(bits) + "_bs" + std::to_string(bs);
            pts.push_back(p);
        }
    }
    (void)T;
    (void)D;
    return pts;
}

std::vector<BaselinePoint> kvec_points(const std::vector<float> & block,
                                       uint32_t T, uint32_t D) {
    using namespace cyber_llama;
    std::vector<BaselinePoint> pts;
    const uint8_t bits_list[] = {2u, 4u, 8u, 12u, 16u};
    const uint32_t bs_list[] = {32u, 64u};
    for (uint32_t bs : bs_list) {
        for (uint8_t bits : bits_list) {
            kvec::KvEcConfig ec;
            ec.block_size = bs;
            ec.bits = bits;
            ec.gain = 1.0f;
            ec.decay = 1.0f;
            ec.dither = false;
            ec.lossless_raw = false;
            ec.auto_fallback = true;
            ec.integer_fast_path = true;
            if (!kvec::kv_ec_config_valid(ec)) continue;
            std::vector<uint8_t> w;
            kvec::KvEcStats st;
            if (kvec::kv_ec_encode(block.data(), block.size(), ec, w, &st) !=
                kvec::KvEcStatus::Ok) {
                continue;
            }
            std::vector<float> rec;
            if (kvec::kv_ec_decode(w.data(), w.size(), rec, nullptr) !=
                kvec::KvEcStatus::Ok) {
                continue;
            }
            BaselinePoint p;
            p.bytes = w.size();
            p.error = rel_error(block, rec);
            p.ok = std::isfinite(p.error);
            p.name = "kvec_b" + std::to_string(bits) + "_bs" + std::to_string(bs);
            pts.push_back(p);
        }
    }
    (void)T;
    (void)D;
    return pts;
}

BaselinePoint best_at_error(const std::vector<BaselinePoint> & pts,
                            double max_error, const char * family) {
    BaselinePoint best;
    best.name = std::string(family) + ":none";
    for (const BaselinePoint & p : pts) {
        if (!p.ok || p.error > max_error + 1e-12) continue;
        if (!best.ok || p.bytes < best.bytes) best = p;
    }
    return best;
}

double min_error_at_bytes(const std::vector<BaselinePoint> & pts,
                          uint64_t max_bytes) {
    double best = std::numeric_limits<double>::infinity();
    for (const BaselinePoint & p : pts) {
        if (p.ok && p.bytes <= max_bytes && p.error < best) best = p.error;
    }
    return best;
}

// -----------------------------------------------------------------------------
// Suite 1: contract, labels, config validation, guards
// -----------------------------------------------------------------------------

void test_contract_and_guards() {
    using namespace cyber_llama::kvstack;
    CHECK(contains(stack_execution_class(), "CLASSICAL"));
    CHECK(contains(stack_execution_class(), "no-quantum"));
    CHECK(contains(stack_scope_note(), "SYNTHETIC"));

    CHECK(std::string(stack_status_reason(StackStatus::Ok)) == "OK");
    const StackStatus nodata[] = {
        StackStatus::InvalidArgument, StackStatus::InvalidConfig,
        StackStatus::EmptyInput, StackStatus::ShapeMismatch,
        StackStatus::NonFiniteInput, StackStatus::ErrorBudgetUnsatisfiable,
        StackStatus::ByteBudgetUnsatisfiable, StackStatus::TargetRatioUnsatisfiable,
    };
    for (StackStatus s : nodata) {
        CHECK_MSG(contains(stack_status_reason(s), "NODATA:"),
                  stack_status_reason(s));
    }
    const StackStatus red[] = {
        StackStatus::OverflowLimit, StackStatus::TruncatedWire,
        StackStatus::BadMagic, StackStatus::UnsupportedVersion,
        StackStatus::UnsupportedCodec, StackStatus::MalformedHeader,
        StackStatus::MalformedMetadata, StackStatus::PayloadSizeMismatch,
        StackStatus::TrailingData, StackStatus::ChecksumMismatch,
        StackStatus::ShaMismatch, StackStatus::MalformedPayload,
        StackStatus::DecodeFailed, StackStatus::DecodeNonFinite,
        StackStatus::DimensionMismatch,
    };
    for (StackStatus s : red) {
        CHECK_MSG(contains(stack_status_reason(s), "RED:"),
                  stack_status_reason(s));
    }

    StackConfig cfg;
    std::string why;
    CHECK(stack_config_valid(cfg, &why));
    CHECK(why.empty());
    const std::string canon = stack_config_canonical(cfg);
    CHECK(canon == stack_config_canonical(cfg));
    CHECK(stack_config_digest(cfg) == stack_config_digest(cfg));
    {
        StackConfig c2 = cfg;
        c2.max_rel_error = 0.02;
        CHECK(stack_config_canonical(c2) != canon);
        CHECK(stack_config_digest(c2) != stack_config_digest(cfg));
    }

    auto invalid_cfg = [&](StackConfig bad, const char * label) {
        std::string reason;
        const bool ok = stack_config_valid(bad, &reason);
        CHECK_MSG(!ok, label);
        CHECK_MSG(contains(reason, "NODATA:"), label);
    };
    { StackConfig c = cfg; c.max_rel_error = -0.1; invalid_cfg(c, "neg error"); }
    { StackConfig c = cfg; c.max_rel_error = 1.5; invalid_cfg(c, "error >1"); }
    { StackConfig c = cfg; c.max_rel_error = std::numeric_limits<double>::quiet_NaN();
      invalid_cfg(c, "nan error"); }
    { StackConfig c = cfg; c.max_rank = 0; invalid_cfg(c, "rank0"); }
    { StackConfig c = cfg; c.bits_ladder.clear(); invalid_cfg(c, "bits empty"); }
    { StackConfig c = cfg; c.block_sizes = {0u}; invalid_cfg(c, "bs0"); }
    { StackConfig c = cfg; c.entropy_block_sizes.clear(); invalid_cfg(c, "ent empty"); }
    { StackConfig c = cfg; c.outlier_k_ladder = {0u}; invalid_cfg(c, "outlier k0"); }
    { StackConfig c = cfg; c.rank_ladder = {0u}; invalid_cfg(c, "rank ladder0"); }
    { StackConfig c = cfg; c.max_candidates = 0; invalid_cfg(c, "max cand0"); }
    { StackConfig c = cfg; c.min_compression_ratio = -1.0; invalid_cfg(c, "neg ratio"); }

    std::vector<uint8_t> out(4, 0xAA);
    StackStats st;
    CHECK(kv_stack_compress(nullptr, 8, 8, cfg, out, &st) ==
          StackStatus::InvalidArgument);
    CHECK(out.empty());
    CHECK(contains(stack_status_reason(StackStatus::InvalidArgument), "NODATA:"));
    std::vector<float> tiny(64, 1.0f);
    CHECK(kv_stack_compress(tiny.data(), 0, 8, cfg, out, &st) ==
          StackStatus::EmptyInput);
    CHECK(out.empty());
    CHECK(kv_stack_compress(tiny.data(), 8, 0, cfg, out, &st) ==
          StackStatus::EmptyInput);
    CHECK(kv_stack_compress(tiny.data(), kStackMaxTokens + 1u, 8, cfg, out, &st) ==
          StackStatus::OverflowLimit);
    CHECK(out.empty());
    tiny[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_stack_compress(tiny.data(), 8, 8, cfg, out, &st) ==
          StackStatus::NonFiniteInput);
    CHECK(out.empty());
    tiny[3] = std::numeric_limits<float>::infinity();
    CHECK(kv_stack_compress(tiny.data(), 8, 8, cfg, out, &st) ==
          StackStatus::NonFiniteInput);

    StackConfig bad = cfg;
    bad.max_rel_error = 2.0;
    CHECK(kv_stack_compress(tiny.data(), 8, 8, bad, out, &st) ==
          StackStatus::InvalidConfig);
    CHECK(out.empty());

    std::vector<float> dec;
    CHECK(kv_stack_decompress(nullptr, 0, dec) == StackStatus::InvalidArgument);
    CHECK(dec.empty());
    std::vector<uint8_t> short_wire(10, 0);
    CHECK(kv_stack_decompress(short_wire.data(), short_wire.size(), dec) ==
          StackStatus::TruncatedWire);
    CHECK(dec.empty());
    CHECK(kv_stack_decompress_heads(nullptr, 0, dec) ==
          StackStatus::InvalidArgument);
    StackReceipt bad_r = stack_make_receipt(nullptr, 0);
    CHECK(!bad_r.valid);
    CHECK(contains(bad_r.reason, "NODATA:"));
    CHECK(!stack_verify_receipt(bad_r));
    CHECK(contains(stack_receipt_canonical(bad_r), "valid=0"));
    CHECK(stack_sha256_hex(nullptr, 0).size() == 64);
    CHECK(stack_digest_hex(bad_r.digest).size() == 64);
}

// -----------------------------------------------------------------------------
// Suite 2: composed stack beats individual baselines + actual byte accounting
// -----------------------------------------------------------------------------

cyber_llama::kvstack::StackConfig main_fixture_config() {
    cyber_llama::kvstack::StackConfig cfg;
    cfg.max_rel_error = 0.015;
    cfg.bits_ladder = {2u, 4u, 8u};
    cfg.rank_ladder = {1u, 2u, 3u, 4u};
    cfg.block_sizes = {32u, 64u};
    cfg.entropy_block_sizes = {256u, 4096u};
    cfg.outlier_k_ladder = {2u, 4u};
    cfg.max_rank = 4u;
    cfg.max_candidates = 512u;
    return cfg;
}

void test_composed_fixture(const std::vector<float> & fixture,
                           uint32_t T, uint32_t D,
                           const cyber_llama::kvstack::StackConfig & cfg,
                           const Encoded & enc) {
    using namespace cyber_llama::kvstack;
    CHECK(enc.status == StackStatus::Ok);
    CHECK(!enc.wire.empty());
    const StackStats & st = enc.stats;
    CHECK(st.error_measured);
    CHECK(st.rel_frobenius_error <= cfg.max_rel_error + 1e-9);
    CHECK(st.raw_bytes == static_cast<uint64_t>(T) * D * sizeof(float));
    CHECK(st.wire_bytes == enc.wire.size());
    CHECK(st.header_bytes == kStackHeaderBytes);
    CHECK(st.metadata_bytes > 0 && st.metadata_bytes <= kStackMaxMetaBytes);
    CHECK(st.envelope_bytes == st.header_bytes + st.metadata_bytes);
    CHECK(st.wire_bytes == st.envelope_bytes + st.payload_bytes);
    CHECK(st.raw_bytes > st.wire_bytes);
    const double expect_ratio =
            static_cast<double>(st.raw_bytes) / static_cast<double>(st.wire_bytes);
    CHECK(std::fabs(st.compression_ratio - expect_ratio) < 1e-12);
    CHECK(std::fabs(st.memory_ratio - 1.0 / expect_ratio) < 1e-12);

    // Composed plan selected: SVD front + KvenQuant residual + KVEN entropy.
    CHECK(st.top_codec == StackTopCodec::Split);
    CHECK(st.front_stage == StackFrontStage::Svd);
    CHECK(st.mid_stage == StackMidStage::KvenQuant);
    CHECK(st.back_stage == StackBackStage::KvenEntropy);
    CHECK(st.residual_present);
    CHECK(st.entropy_stage_used);
    CHECK(!st.wire_entropy_wrapped);
    CHECK(!st.fallback_used);
    CHECK(!st.lossless);
    CHECK(!st.head_shared);
    CHECK(!st.outlier_split);
    CHECK(st.rank == 3u);
    CHECK(st.bits == 4u);
    CHECK(st.block_size == 64u);
    CHECK(st.residual_tag == static_cast<uint32_t>(StackResidualTag::KvenQuant));
    CHECK(contains(st.plan, "split_svd_r3_kvenq_b4_bs64"));
    CHECK(st.container_bytes == 16u);
    CHECK(st.front_stage_bytes > 0);
    CHECK(st.mid_stage_bytes > 0);
    CHECK(st.entropy_stage_bytes > 0);
    CHECK(st.envelope_bytes + st.container_bytes + st.front_stage_bytes +
          st.mid_stage_bytes + st.entropy_stage_bytes == st.wire_bytes);
    CHECK(st.front_stage_rel_error > 0.0);
    CHECK(st.front_stage_rel_error < 0.1);
    CHECK(std::fabs(st.mid_stage_rel_error - st.rel_frobenius_error) < 1e-15);
    CHECK(st.mae > 0.0);
    CHECK(st.max_abs_error > 0.0);
    CHECK(st.candidates_evaluated == st.candidates.size());
    CHECK(st.candidates_feasible > 0);
    CHECK(st.candidates_feasible <= st.candidates_evaluated);
    CHECK(st.plan_digest != 0);
    bool selected_in_log = false;
    for (const StackCandidateRecord & rec : st.candidates) {
        if (rec.plan == st.plan && rec.feasible &&
            rec.wire_bytes == st.wire_bytes &&
            std::fabs(rec.rel_frobenius_error - st.rel_frobenius_error) < 1e-15) {
            selected_in_log = true;
        }
    }
    CHECK(selected_in_log);

    // Decode inverse + exact measured agreement.
    std::vector<float> rec;
    uint32_t ot = 0, od = 0;
    StackStats dstats;
    CHECK(decode_block(enc.wire, rec, &ot, &od, &dstats) == StackStatus::Ok);
    CHECK(ot == T);
    CHECK(od == D);
    CHECK(rec.size() == fixture.size());
    CHECK(rel_error(fixture, rec) <= cfg.max_rel_error + 1e-9);
    CHECK(std::fabs(rel_error(fixture, rec) - st.rel_frobenius_error) < 1e-12);
    CHECK(!dstats.error_measured);
    CHECK(dstats.wire_bytes == enc.wire.size());
    CHECK(dstats.raw_bytes == st.raw_bytes);
    CHECK(dstats.top_codec == st.top_codec);
    CHECK(dstats.front_stage == st.front_stage);
    CHECK(dstats.mid_stage == st.mid_stage);
    CHECK(dstats.back_stage == st.back_stage);
    CHECK(dstats.rank == st.rank);
    CHECK(dstats.bits == st.bits);
    CHECK(dstats.block_size == st.block_size);
    CHECK(dstats.receipt_sha256 == stack_sha256_hex(enc.wire.data(), enc.wire.size()));

    // Receipt.
    const StackReceipt r = stack_make_receipt(enc.wire.data(), enc.wire.size());
    CHECK(r.valid);
    CHECK(r.status == StackStatus::Ok);
    CHECK(stack_verify_receipt(r));
    CHECK(r.top_codec == st.top_codec);
    CHECK(r.front_stage == st.front_stage);
    CHECK(r.mid_stage == st.mid_stage);
    CHECK(r.back_stage == st.back_stage);
    CHECK(r.heads == 1u && r.tokens == T && r.dim == D);
    CHECK(r.raw_bytes == st.raw_bytes);
    CHECK(r.wire_bytes == enc.wire.size());
    CHECK(r.metadata_bytes == st.metadata_bytes);
    CHECK(std::fabs(r.reported_rel_error - st.rel_frobenius_error) < 1e-12);
    CHECK(r.sha256_hex == st.receipt_sha256);
    const std::string rc = stack_receipt_canonical(r);
    CHECK(rc == stack_receipt_canonical(r));
    CHECK(contains(rc, "valid=1"));
    CHECK(st.receipt_canonical == rc || contains(st.receipt_canonical, "valid=1"));

    // ---- Individual baselines at equal error target -----------------------
    const double target = cfg.max_rel_error;
    const uint64_t stack_bytes = enc.wire.size();

    const BaselinePoint astr_target = direct_astr(fixture, T, D, target, "astr");
    CHECK_MSG(astr_target.ok, "astr target baseline failed");
    CHECK(astr_target.error <= target + 1e-9);
    CHECK_MSG(stack_bytes < astr_target.bytes,
              "stack=" + std::to_string(stack_bytes) +
              " astr=" + std::to_string(astr_target.bytes));

    std::vector<BaselinePoint> all_pts;
    for (double t : {0.0025, 0.005, 0.01, 0.015, 0.03, 0.07, 0.15}) {
        BaselinePoint p = direct_astr(fixture, T, D, t, "astr");
        if (p.ok) all_pts.push_back(p);
    }
    const std::vector<BaselinePoint> kq_pts = kvql_points(fixture, T, D);
    const std::vector<BaselinePoint> ke_pts = kvec_points(fixture, T, D);
    all_pts.insert(all_pts.end(), kq_pts.begin(), kq_pts.end());
    all_pts.insert(all_pts.end(), ke_pts.begin(), ke_pts.end());
    const BaselinePoint kvql_target = best_at_error(kq_pts, target, "kvql");
    CHECK_MSG(kvql_target.ok, "kvql target baseline failed");
    CHECK_MSG(stack_bytes < kvql_target.bytes,
              "stack=" + std::to_string(stack_bytes) +
              " kvql=" + std::to_string(kvql_target.bytes));
    const BaselinePoint kvec_target = best_at_error(ke_pts, target, "kvec");
    CHECK_MSG(kvec_target.ok, "kvec target baseline failed");
    CHECK_MSG(stack_bytes < kvec_target.bytes,
              "stack=" + std::to_string(stack_bytes) +
              " kvec=" + std::to_string(kvec_target.bytes));

    // Entropy-alone baseline: KvenQuant without the SVD front, same envelope.
    StackConfig only_kven = cfg;
    only_kven.enable_astr = false;
    only_kven.enable_kvql = false;
    only_kven.enable_kvec = false;
    only_kven.enable_outlier = false;
    only_kven.enable_head_share = false;
    only_kven.enable_kven_quant = true;
    only_kven.enable_split = false;
    only_kven.lossless_fallback = false;
    only_kven.max_candidates = 64u;
    const Encoded entropy_alone = compress_block(fixture, T, D, only_kven);
    CHECK(entropy_alone.status == StackStatus::Ok);
    CHECK(entropy_alone.stats.rel_frobenius_error <= target + 1e-9);
    CHECK(entropy_alone.stats.top_codec == StackTopCodec::KvenQuant);
    CHECK_MSG(stack_bytes < entropy_alone.wire.size(),
              "stack=" + std::to_string(stack_bytes) +
              " entropy_alone=" + std::to_string(entropy_alone.wire.size()));
    BaselinePoint e_pt;
    e_pt.ok = true;
    e_pt.bytes = entropy_alone.wire.size();
    e_pt.error = entropy_alone.stats.rel_frobenius_error;
    e_pt.name = "entropy_alone_target";
    all_pts.push_back(e_pt);
    {
        StackConfig loose = only_kven;
        loose.max_rel_error = 0.10;
        const Encoded e2 = compress_block(fixture, T, D, loose);
        if (e2.status == StackStatus::Ok) {
            BaselinePoint p;
            p.ok = true;
            p.bytes = e2.wire.size();
            p.error = e2.stats.rel_frobenius_error;
            p.name = "entropy_alone_loose";
            all_pts.push_back(p);
        }
    }

    // Equal-byte honesty: no individual baseline point at or below the stack's
    // actual wire bytes achieves a lower error than the composed stack.
    const double base_min_err = min_error_at_bytes(all_pts, stack_bytes);
    if (std::isfinite(base_min_err)) {
        CHECK_MSG(st.rel_frobenius_error <= base_min_err + 1e-12,
                  "stack_err=" + std::to_string(st.rel_frobenius_error) +
                  " baseline_err_at_equal_bytes=" + std::to_string(base_min_err));
    }
}

// -----------------------------------------------------------------------------
// Suite 3: determinism
// -----------------------------------------------------------------------------

void test_determinism(const std::vector<float> & fixture, uint32_t T, uint32_t D,
                      const cyber_llama::kvstack::StackConfig & cfg,
                      const Encoded & enc) {
    using namespace cyber_llama::kvstack;
    const Encoded again = compress_block(fixture, T, D, cfg);
    CHECK(again.status == StackStatus::Ok);
    CHECK(again.wire == enc.wire);
    CHECK(again.stats.wire_bytes == enc.stats.wire_bytes);
    CHECK(again.stats.plan == enc.stats.plan);
    CHECK(again.stats.plan_digest == enc.stats.plan_digest);
    CHECK(again.stats.rel_frobenius_error == enc.stats.rel_frobenius_error);
    CHECK(again.stats.receipt_sha256 == enc.stats.receipt_sha256);
    CHECK(again.stats.candidates_evaluated == enc.stats.candidates_evaluated);
    CHECK(again.stats.candidates_feasible == enc.stats.candidates_feasible);
    CHECK(again.stats.candidates.size() == enc.stats.candidates.size());
    for (size_t i = 0; i < enc.stats.candidates.size(); ++i) {
        CHECK(again.stats.candidates[i].plan == enc.stats.candidates[i].plan);
        CHECK(again.stats.candidates[i].wire_bytes ==
              enc.stats.candidates[i].wire_bytes);
        CHECK(again.stats.candidates[i].feasible ==
              enc.stats.candidates[i].feasible);
    }
    std::vector<float> r1, r2;
    CHECK(decode_block(enc.wire, r1) == StackStatus::Ok);
    CHECK(decode_block(again.wire, r2) == StackStatus::Ok);
    CHECK(bit_equal(r1, r2));
}

// -----------------------------------------------------------------------------
// Suite 4: tamper / truncation / forged metadata / guarded header fields
// -----------------------------------------------------------------------------

void test_tamper_and_truncation(const std::vector<uint8_t> & wire) {
    using namespace cyber_llama::kvstack;
    std::vector<float> out;
    CHECK(decode_block(wire, out) == StackStatus::Ok);

    auto expect_red = [&](const std::vector<uint8_t> & w, StackStatus expect,
                          const char * label) {
        std::vector<float> o;
        StackStats st;
        const uint8_t dummy = 0;
        const StackStatus s = kv_stack_decompress(
                w.empty() ? &dummy : w.data(), w.size(), o, nullptr, nullptr, &st);
        CHECK_MSG(s != StackStatus::Ok, label);
        CHECK_MSG(o.empty(), label);
        CHECK_MSG(contains(stack_status_reason(s), "RED:"), label);
        if (expect != StackStatus::Ok) {
            CHECK_MSG(s == expect, std::string(label) + " got=" +
                      stack_status_reason(s) + " want=" + stack_status_reason(expect));
        }
    };

    {
        std::vector<uint8_t> w = wire;
        w[0] = 'X';
        expect_red(w, StackStatus::BadMagic, "magic");
    }
    {
        std::vector<uint8_t> w = wire;
        w[4] = 2;
        expect_red(w, StackStatus::UnsupportedVersion, "version");
    }
    {
        std::vector<uint8_t> w = wire;
        w[6] = 99;
        expect_red(w, StackStatus::UnsupportedCodec, "top codec");
    }
    {
        std::vector<uint8_t> w = wire;
        w[7] |= 0x80u;
        expect_red(w, StackStatus::MalformedHeader, "unknown flag");
    }
    {
        std::vector<uint8_t> w = wire;
        w[56] ^= 0x01u;
        expect_red(w, StackStatus::MalformedHeader, "reserved0");
    }
    {
        std::vector<uint8_t> w = wire;
        w[96] = 99;
        expect_red(w, StackStatus::MalformedHeader, "front stage enum");
    }
    {
        std::vector<uint8_t> w = wire;
        w[104] = 99;
        expect_red(w, StackStatus::MalformedHeader, "residual tag enum");
    }
    {
        std::vector<uint8_t> w = wire;
        w[48] ^= 0x01u;
        expect_red(w, StackStatus::ChecksumMismatch, "checksum flip");
    }
    {
        std::vector<uint8_t> w = wire;
        w[64] ^= 0x01u;
        expect_red(w, StackStatus::ShaMismatch, "sha flip");
    }
    {
        std::vector<uint8_t> w = wire;
        const uint32_t meta_len = read_u32_le(w.data() + 20);
        const size_t payload_off = kStackHeaderBytes + meta_len;
        w[payload_off + (w.size() - payload_off) / 2] ^= 0x01u;
        expect_red(w, StackStatus::ChecksumMismatch, "payload flip");
    }
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0x00);
        expect_red(w, StackStatus::TrailingData, "trailing");
    }
    {
        std::vector<uint8_t> w = wire;
        w.pop_back();
        expect_red(w, StackStatus::TruncatedWire, "truncate last");
    }
    {
        std::vector<uint8_t> w(wire.begin(), wire.begin() + 127);
        expect_red(w, StackStatus::TruncatedWire, "truncate header");
    }
    {
        std::vector<uint8_t> w(wire.begin(), wire.begin() + 64);
        expect_red(w, StackStatus::TruncatedWire, "truncate mid header");
    }
    {
        std::vector<uint8_t> w = wire;
        const uint32_t meta_len = read_u32_le(w.data() + 20);
        w.resize(kStackHeaderBytes + meta_len / 2);
        expect_red(w, StackStatus::TruncatedWire, "truncate meta");
    }
    {
        std::vector<uint8_t> w;
        expect_red(w, StackStatus::TruncatedWire, "empty wire");
    }
    {
        std::vector<uint8_t> w = wire;
        w[kStackHeaderBytes] = 'X';
        CHECK(reseal(w));
        expect_red(w, StackStatus::MalformedMetadata, "bad metadata prefix");
    }
    {
        std::vector<uint8_t> w = wire;
        w[112] ^= 0x01u;
        CHECK(reseal(w));
        expect_red(w, StackStatus::MalformedMetadata, "plan digest mismatch");
    }
    {
        std::vector<uint8_t> w = wire;
        w[6] = 99;
        CHECK(reseal(w));
        expect_red(w, StackStatus::UnsupportedCodec, "resealed bad top");
    }
    {
        std::vector<uint8_t> w = wire;
        w[96] = 99;
        CHECK(reseal(w));
        expect_red(w, StackStatus::MalformedHeader, "resealed bad stage");
    }
    {
        std::vector<uint8_t> w = wire;
        w[7] |= kStackFlagWireEntropy;
        CHECK(reseal(w));
        expect_red(w, StackStatus::MalformedPayload, "forged wire-entropy flag");
    }
    {
        // Payload size field forged with valid integrity: mismatch is RED.
        std::vector<uint8_t> w = wire;
        uint64_t plen = read_u64_le(w.data() + 32);
        plen = plen + 1u;
        write_u64_le(w.data() + 32, plen);
        CHECK(reseal(w));
        std::vector<float> o;
        const StackStatus s = kv_stack_decompress(w.data(), w.size(), o);
        CHECK(s == StackStatus::TruncatedWire || s == StackStatus::TrailingData ||
              s == StackStatus::ChecksumMismatch || s == StackStatus::MalformedHeader);
        CHECK(o.empty());
    }
    {
        // Reseal a valid wire: decode still succeeds.
        std::vector<uint8_t> w = wire;
        CHECK(reseal(w));
        std::vector<float> o;
        CHECK(decode_block(w, o) == StackStatus::Ok);
    }
    const StackReceipt bad = stack_make_receipt(wire.data(), wire.size() - 1);
    CHECK(!bad.valid);
    CHECK(!stack_verify_receipt(bad));
    CHECK(contains(stack_receipt_canonical(bad), "valid=0"));
}

// -----------------------------------------------------------------------------
// Suite 5: exact lossless fallback, raw guards, budgets, max_candidates
// -----------------------------------------------------------------------------

void test_fallback_and_controls() {
    using namespace cyber_llama::kvstack;
    const uint32_t T = 16, D = 16;
    const std::vector<float> fixture = make_small_structured(T, D);

    // Forced exact raw fallback.
    StackConfig raw_cfg;
    raw_cfg.force_lossless = true;
    raw_cfg.max_candidates = 8u;
    const Encoded raw = compress_block(fixture, T, D, raw_cfg);
    CHECK(raw.status == StackStatus::Ok);
    CHECK(raw.stats.top_codec == StackTopCodec::Raw);
    CHECK(raw.stats.lossless);
    CHECK(raw.stats.fallback_used);
    CHECK(raw.stats.fallback_reason == "forced-lossless");
    CHECK(raw.stats.rel_frobenius_error == 0.0);
    CHECK(raw.stats.max_abs_error == 0.0);
    CHECK(raw.stats.wire_bytes == raw.stats.envelope_bytes + raw.stats.raw_bytes);
    CHECK(raw.wire.size() == raw.stats.wire_bytes);
    CHECK(raw.stats.candidates_evaluated == 1u);
    std::vector<float> rec;
    CHECK(decode_block(raw.wire, rec) == StackStatus::Ok);
    CHECK(bit_equal(fixture, rec));

    // Raw wire guards: lossless flag is mandatory; outer entropy wrap forbidden.
    {
        std::vector<uint8_t> w = raw.wire;
        w[7] &= static_cast<uint8_t>(~kStackFlagLossless);
        CHECK(reseal(w));
        std::vector<float> o;
        CHECK(decode_block(w, o) == StackStatus::MalformedHeader);
        CHECK(o.empty());
    }
    {
        std::vector<uint8_t> w = raw.wire;
        w[7] |= kStackFlagWireEntropy;
        CHECK(reseal(w));
        std::vector<float> o;
        CHECK(decode_block(w, o) == StackStatus::MalformedHeader);
        CHECK(o.empty());
    }

    // max_rel_error == 0 (exact) chooses raw on non-exact synthetic floats.
    {
        std::vector<float> rnd = make_random(16, 16, 0x5151ULL);
        StackConfig cfg;
        cfg.max_rel_error = 0.0;
        cfg.lossless_fallback = true;
        cfg.bits_ladder = {4u, 8u};
        cfg.rank_ladder = {1u};
        cfg.block_sizes = {32u};
        cfg.entropy_block_sizes = {256u};
        cfg.outlier_k_ladder = {2u};
        cfg.max_rank = 2u;
        cfg.max_candidates = 128u;
        const Encoded e = compress_block(rnd, 16, 16, cfg);
        CHECK(e.status == StackStatus::Ok);
        CHECK(e.stats.top_codec == StackTopCodec::Raw);
        CHECK(e.stats.lossless);
        CHECK(e.stats.fallback_used);
        CHECK(e.stats.rel_frobenius_error == 0.0);
        std::vector<float> o;
        CHECK(decode_block(e.wire, o) == StackStatus::Ok);
        CHECK(bit_equal(rnd, o));
    }

    // Lossless fallback disabled and no codec meets an exact target.
    {
        std::vector<float> rnd = make_random(16, 16, 0x5152ULL);
        StackConfig cfg;
        cfg.max_rel_error = 0.0;
        cfg.lossless_fallback = false;
        cfg.enable_astr = false;
        cfg.enable_kvql = false;
        cfg.enable_kvec = true;
        cfg.enable_outlier = false;
        cfg.enable_head_share = false;
        cfg.enable_kven_quant = false;
        cfg.enable_split = false;
        cfg.bits_ladder = {8u};
        cfg.rank_ladder = {1u};
        cfg.block_sizes = {32u};
        cfg.entropy_block_sizes = {256u};
        cfg.outlier_k_ladder = {2u};
        cfg.max_rank = 1u;
        cfg.max_candidates = 32u;
        const Encoded e = compress_block(rnd, 16, 16, cfg);
        CHECK(e.status == StackStatus::ErrorBudgetUnsatisfiable);
        CHECK(e.wire.empty());
        CHECK(contains(stack_status_reason(e.status), "NODATA:"));
        CHECK(e.stats.candidates_feasible == 0);
    }

    // Byte budget: feasible then infeasible.
    {
        std::vector<float> blk = make_lowrank_sparse(24, 24);
        StackConfig cfg;
        cfg.max_rel_error = 0.05;
        cfg.bits_ladder = {4u, 8u};
        cfg.rank_ladder = {1u, 2u, 3u};
        cfg.block_sizes = {32u};
        cfg.entropy_block_sizes = {256u};
        cfg.outlier_k_ladder = {2u};
        cfg.max_rank = 3u;
        cfg.max_candidates = 128u;
        cfg.max_wire_bytes = static_cast<uint64_t>(24u * 24u * 4u);
        const Encoded ok = compress_block(blk, 24, 24, cfg);
        CHECK(ok.status == StackStatus::Ok);
        CHECK(ok.wire.size() <= cfg.max_wire_bytes);
        StackConfig tight = cfg;
        tight.max_wire_bytes = 64u;
        const Encoded no = compress_block(blk, 24, 24, tight);
        CHECK(no.status == StackStatus::ByteBudgetUnsatisfiable);
        CHECK(no.wire.empty());
        CHECK(contains(stack_status_reason(no.status), "NODATA:"));
    }

    // Min compression ratio: feasible then infeasible.
    {
        std::vector<float> blk = make_lowrank_sparse(24, 24);
        StackConfig cfg;
        cfg.max_rel_error = 0.05;
        cfg.bits_ladder = {4u, 8u};
        cfg.rank_ladder = {1u, 2u, 3u};
        cfg.block_sizes = {32u};
        cfg.entropy_block_sizes = {256u};
        cfg.outlier_k_ladder = {2u};
        cfg.max_rank = 3u;
        cfg.max_candidates = 128u;
        cfg.min_compression_ratio = 1.5;
        const Encoded ok = compress_block(blk, 24, 24, cfg);
        CHECK(ok.status == StackStatus::Ok);
        CHECK(ok.stats.compression_ratio >= 1.5 - 1e-12);
        StackConfig impossible = cfg;
        impossible.min_compression_ratio = 1000.0;
        const Encoded no = compress_block(blk, 24, 24, impossible);
        CHECK(no.status == StackStatus::TargetRatioUnsatisfiable);
        CHECK(no.wire.empty());
        CHECK(contains(stack_status_reason(no.status), "NODATA:"));
    }

    // max_candidates actually bounds deterministic search: only Raw evaluated.
    {
        StackConfig cfg;
        cfg.max_rel_error = 0.05;
        cfg.max_candidates = 1u;
        cfg.lossless_fallback = true;
        const Encoded e = compress_block(fixture, T, D, cfg);
        CHECK(e.status == StackStatus::Ok);
        CHECK(e.stats.candidates_evaluated == 1u);
        CHECK(e.stats.candidates.size() == 1u);
        CHECK(e.stats.top_codec == StackTopCodec::Raw);
    }

    // All families disabled: typed NODATA error, never a fabricated pass.
    {
        StackConfig cfg;
        cfg.enable_astr = false;
        cfg.enable_kvql = false;
        cfg.enable_kvec = false;
        cfg.enable_outlier = false;
        cfg.enable_head_share = false;
        cfg.enable_kven_quant = false;
        cfg.enable_split = false;
        cfg.lossless_fallback = false;
        const Encoded e = compress_block(fixture, T, D, cfg);
        CHECK(e.status == StackStatus::ErrorBudgetUnsatisfiable);
        CHECK(e.wire.empty());
        CHECK(e.stats.candidates_evaluated == 0u);
    }
}

// -----------------------------------------------------------------------------
// Suite 6: per-family roundtrips + residual codec branches
// -----------------------------------------------------------------------------

struct FamilyResult {
    bool ok = false;
    cyber_llama::kvstack::StackStatus status =
            cyber_llama::kvstack::StackStatus::InvalidArgument;
    Encoded enc;
    std::vector<float> rec;
};

FamilyResult run_family(const std::vector<float> & block, uint32_t T, uint32_t D,
                        const cyber_llama::kvstack::StackConfig & cfg,
                        cyber_llama::kvstack::StackTopCodec expect_top) {
    using namespace cyber_llama::kvstack;
    FamilyResult r;
    r.enc = compress_block(block, T, D, cfg);
    r.status = r.enc.status;
    if (r.enc.status == StackStatus::Ok) {
        r.status = decode_block(r.enc.wire, r.rec);
    }
    if (r.status != StackStatus::Ok) return r;
    CHECK(r.enc.stats.top_codec == expect_top);
    CHECK(r.enc.stats.error_measured);
    CHECK(r.enc.stats.wire_bytes == r.enc.wire.size());
    CHECK(r.enc.stats.wire_bytes ==
          r.enc.stats.envelope_bytes + r.enc.stats.payload_bytes);
    CHECK(r.rec.size() == block.size());
    const double err = rel_error(block, r.rec);
    CHECK(err <= cfg.max_rel_error + 1e-9);
    CHECK(std::fabs(err - r.enc.stats.rel_frobenius_error) < 1e-12);
    CHECK(r.enc.stats.receipt_sha256 ==
          stack_sha256_hex(r.enc.wire.data(), r.enc.wire.size()));
    const StackReceipt rc = stack_make_receipt(r.enc.wire.data(), r.enc.wire.size());
    CHECK(rc.valid);
    CHECK(stack_verify_receipt(rc));
    r.ok = true;
    return r;
}

cyber_llama::kvstack::StackConfig only_family(
        cyber_llama::kvstack::StackTopCodec top, double max_error) {
    using namespace cyber_llama::kvstack;
    StackConfig cfg;
    cfg.max_rel_error = max_error;
    cfg.enable_astr = false;
    cfg.enable_kvql = false;
    cfg.enable_kvec = false;
    cfg.enable_outlier = false;
    cfg.enable_head_share = false;
    cfg.enable_kven_quant = false;
    cfg.enable_split = false;
    cfg.lossless_fallback = false;
    cfg.max_candidates = 64u;
    cfg.bits_ladder = {4u, 8u};
    cfg.rank_ladder = {1u, 2u};
    cfg.block_sizes = {32u};
    cfg.entropy_block_sizes = {256u};
    cfg.outlier_k_ladder = {2u};
    cfg.max_rank = 2u;
    switch (top) {
        case StackTopCodec::Astr: cfg.enable_astr = true; break;
        case StackTopCodec::Kvql: cfg.enable_kvql = true; break;
        case StackTopCodec::Kvec: cfg.enable_kvec = true; break;
        case StackTopCodec::Outlier:
            cfg.enable_outlier = true; break;
        case StackTopCodec::KvenQuant: cfg.enable_kven_quant = true; break;
        case StackTopCodec::Split:
            cfg.enable_split = true;
            cfg.enable_kven_quant = true;
            cfg.bits_ladder = {4u};
            cfg.rank_ladder = {1u, 2u};
            cfg.block_sizes = {32u};
            break;
        default: break;
    }
    return cfg;
}

void test_family_roundtrips() {
    using namespace cyber_llama::kvstack;
    const uint32_t T = 16, D = 16;
    const std::vector<float> block = make_small_structured(T, D);

    {
        StackConfig cfg = only_family(StackTopCodec::Astr, 0.35);
        const FamilyResult r = run_family(block, T, D, cfg, StackTopCodec::Astr);
        CHECK(r.ok);
        CHECK(r.enc.stats.mid_stage == StackMidStage::Astr);
    }
    {
        StackConfig cfg = only_family(StackTopCodec::Kvql, 0.35);
        const FamilyResult r = run_family(block, T, D, cfg, StackTopCodec::Kvql);
        CHECK(r.ok);
        CHECK(r.enc.stats.mid_stage == StackMidStage::Kvql);
    }
    {
        StackConfig cfg = only_family(StackTopCodec::Kvec, 0.35);
        const FamilyResult r = run_family(block, T, D, cfg, StackTopCodec::Kvec);
        CHECK(r.ok);
        CHECK(r.enc.stats.mid_stage == StackMidStage::Kvec);
    }
    {
        StackConfig cfg = only_family(StackTopCodec::Outlier, 0.35);
        const FamilyResult r = run_family(block, T, D, cfg, StackTopCodec::Outlier);
        CHECK(r.ok);
        CHECK(r.enc.stats.outlier_split);
    }
    {
        StackConfig cfg = only_family(StackTopCodec::KvenQuant, 0.35);
        cfg.bits_ladder = {8u};
        const FamilyResult r = run_family(block, T, D, cfg,
                                          StackTopCodec::KvenQuant);
        CHECK(r.ok);
        CHECK(r.enc.stats.mid_stage == StackMidStage::KvenQuant);
        CHECK(r.enc.stats.back_stage == StackBackStage::KvenEntropy);
        CHECK(r.enc.stats.entropy_stage_used);
        CHECK(r.enc.stats.envelope_bytes + r.enc.stats.mid_stage_bytes +
              r.enc.stats.entropy_stage_bytes == r.enc.stats.wire_bytes);
    }
    {
        // Split with residual (KvenQuant residual allowed); tight target makes
        // the entropy-alone codec infeasible at 4 bits while the SVD split wins.
        const std::vector<float> sparse = make_lowrank_sparse(64, 64);
        StackConfig cfg;
        cfg.max_rel_error = 0.015;
        cfg.enable_astr = false;
        cfg.enable_kvql = false;
        cfg.enable_kvec = false;
        cfg.enable_outlier = false;
        cfg.enable_head_share = false;
        cfg.enable_kven_quant = true;
        cfg.enable_split = true;
        cfg.lossless_fallback = false;
        cfg.bits_ladder = {4u};
        cfg.rank_ladder = {1u, 2u, 3u, 4u};
        cfg.block_sizes = {64u};
        cfg.entropy_block_sizes = {4096u};
        cfg.outlier_k_ladder = {2u};
        cfg.max_rank = 4u;
        cfg.max_candidates = 64u;
        const FamilyResult r = run_family(sparse, 64, 64, cfg,
                                          StackTopCodec::Split);
        CHECK(r.ok);
        CHECK(r.enc.stats.front_stage == StackFrontStage::Svd);
        CHECK(r.enc.stats.rank >= 1u);
        CHECK(r.enc.stats.container_bytes == 16u);
        CHECK(r.enc.stats.front_stage_bytes > 0);
        CHECK(r.enc.stats.mid_stage == StackMidStage::KvenQuant);
        CHECK(r.enc.stats.residual_present);
    }

    // Composed split with KVQL residual forced on the sparse fixture.
    {
        const std::vector<float> sparse = make_lowrank_sparse(64, 64);
        StackConfig cfg;
        cfg.max_rel_error = 0.005;
        cfg.enable_astr = false;
        cfg.enable_kvql = true;
        cfg.enable_kvec = false;
        cfg.enable_outlier = false;
        cfg.enable_head_share = false;
        cfg.enable_kven_quant = false;
        cfg.enable_split = true;
        cfg.lossless_fallback = false;
        cfg.bits_ladder = {2u, 4u};
        cfg.rank_ladder = {3u};
        cfg.block_sizes = {32u};
        cfg.entropy_block_sizes = {256u};
        cfg.outlier_k_ladder = {2u};
        cfg.max_rank = 3u;
        cfg.max_candidates = 64u;
        const FamilyResult r = run_family(sparse, 64, 64, cfg,
                                          StackTopCodec::Split);
        CHECK(r.ok);
        CHECK(r.enc.stats.mid_stage == StackMidStage::Kvql);
        CHECK(r.enc.stats.residual_tag ==
              static_cast<uint32_t>(StackResidualTag::Kvql));
        CHECK(r.enc.stats.front_stage_bytes > 0);
        CHECK(r.enc.stats.mid_stage_bytes > 0);
    }

    // Composed split with KVEC residual forced on the sparse fixture.
    {
        const std::vector<float> sparse = make_lowrank_sparse(64, 64);
        StackConfig cfg;
        cfg.max_rel_error = 0.03;
        cfg.enable_astr = false;
        cfg.enable_kvql = false;
        cfg.enable_kvec = true;
        cfg.enable_outlier = false;
        cfg.enable_head_share = false;
        cfg.enable_kven_quant = false;
        cfg.enable_split = true;
        cfg.lossless_fallback = false;
        cfg.bits_ladder = {4u};
        cfg.rank_ladder = {3u};
        cfg.block_sizes = {32u};
        cfg.entropy_block_sizes = {256u};
        cfg.outlier_k_ladder = {2u};
        cfg.max_rank = 3u;
        cfg.max_candidates = 64u;
        const FamilyResult r = run_family(sparse, 64, 64, cfg,
                                          StackTopCodec::Split);
        CHECK(r.ok);
        CHECK(r.enc.stats.mid_stage == StackMidStage::Kvec);
        CHECK(r.enc.stats.residual_tag ==
              static_cast<uint32_t>(StackResidualTag::Kvec));
    }

    // Outer KVEN wire wrap path: zero-heavy KVQL wire shrinks losslessly.
    {
        std::vector<float> z(32u * 32u, 0.0f);
        StackConfig cfg;
        cfg.max_rel_error = 0.05;
        cfg.enable_astr = false;
        cfg.enable_kvql = true;
        cfg.enable_kvec = false;
        cfg.enable_outlier = false;
        cfg.enable_head_share = false;
        cfg.enable_kven_quant = false;
        cfg.enable_split = false;
        cfg.enable_wire_entropy = true;
        cfg.lossless_fallback = false;
        cfg.bits_ladder = {4u};
        cfg.rank_ladder = {1u};
        cfg.block_sizes = {32u};
        cfg.entropy_block_sizes = {256u};
        cfg.outlier_k_ladder = {2u};
        cfg.max_rank = 1u;
        cfg.max_candidates = 32u;
        const FamilyResult r = run_family(z, 32, 32, cfg, StackTopCodec::Kvql);
        CHECK(r.ok);
        CHECK(r.enc.stats.wire_entropy_wrapped);
        CHECK(r.enc.stats.back_stage == StackBackStage::WireEntropy);
        CHECK(r.enc.stats.entropy_stage_used);
        CHECK(r.enc.stats.mid_stage_bytes > r.enc.stats.entropy_stage_bytes);
        CHECK(r.enc.stats.wire_bytes == r.enc.stats.envelope_bytes +
                                        r.enc.stats.entropy_stage_bytes);
    }
}

// -----------------------------------------------------------------------------
// Suite 7: multi-head head-sharing front/top, guards
// -----------------------------------------------------------------------------

void test_multihead() {
    using namespace cyber_llama::kvstack;
    const uint32_t H = 4, T = 24, D = 24, R = 2;
    Rng rng(0xABCDEF123456789ULL);
    std::vector<float> L(static_cast<size_t>(T) * R);
    std::vector<float> B(static_cast<size_t>(R) * D);
    for (float & x : L) x = rng.uni(-1.0f, 1.0f);
    for (float & x : B) x = rng.uni(-1.0f, 1.0f);
    std::vector<float> A(static_cast<size_t>(H) * T * D);
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t i = 0; i < T; ++i) {
            for (uint32_t j = 0; j < D; ++j) {
                double s = 0.0;
                for (uint32_t k = 0; k < R; ++k) {
                    s += static_cast<double>(L[i * R + k]) *
                         (static_cast<double>(B[k * D + j]) * (1.0 + 0.1 * h)) *
                         (4.0 - k);
                }
                s += 0.01 * static_cast<double>(rng.uni(-1.0f, 1.0f));
                A[(static_cast<size_t>(h) * T + i) * D + j] = static_cast<float>(s);
            }
        }
    }
    StackConfig cfg;
    cfg.max_rel_error = 0.35;
    cfg.enable_astr = false;
    cfg.enable_kvql = false;
    cfg.enable_kvec = false;
    cfg.enable_outlier = false;
    cfg.enable_kven_quant = false;
    cfg.enable_split = false;
    cfg.enable_head_share = true;
    cfg.lossless_fallback = false;
    cfg.rank_ladder = {1u, 2u};
    cfg.bits_ladder = {4u};
    cfg.block_sizes = {32u};
    cfg.entropy_block_sizes = {256u};
    cfg.outlier_k_ladder = {2u};
    cfg.max_rank = 2u;
    cfg.max_candidates = 32u;
    std::vector<uint8_t> wire;
    StackStats st;
    CHECK(kv_stack_compress_heads(A.data(), H, T, D, cfg, wire, &st) ==
          StackStatus::Ok);
    CHECK(st.top_codec == StackTopCodec::HeadShare);
    CHECK(st.front_stage == StackFrontStage::HeadShare);
    CHECK(st.head_shared);
    CHECK(st.error_measured);
    CHECK(st.error_measured && st.rel_frobenius_error <= cfg.max_rel_error + 1e-9);
    CHECK(st.wire_bytes == wire.size());
    CHECK(st.wire_bytes == st.envelope_bytes + st.payload_bytes);
    CHECK(st.raw_bytes == static_cast<uint64_t>(H) * T * D * sizeof(float));

    std::vector<float> rec;
    uint32_t oh = 0, ot = 0, od = 0;
    StackStats dstat;
    CHECK(kv_stack_decompress_heads(wire.data(), wire.size(), rec,
                                    &oh, &ot, &od, &dstat) == StackStatus::Ok);
    CHECK(oh == H && ot == T && od == D);
    CHECK(rec.size() == A.size());
    CHECK(rel_error(A, rec) <= cfg.max_rel_error + 1e-9);
    CHECK(std::fabs(rel_error(A, rec) - st.rel_frobenius_error) < 1e-12);
    CHECK(dstat.top_codec == StackTopCodec::HeadShare);
    CHECK(dstat.head_shared);

    // Single-block decode rejects a multi-head wire with typed RED.
    std::vector<float> single_out;
    CHECK(kv_stack_decompress(wire.data(), wire.size(), single_out) ==
          StackStatus::DimensionMismatch);
    CHECK(single_out.empty());
    (void)kv_stack_compress_heads;
}

// -----------------------------------------------------------------------------
// Suite 8: honest behavior on random data (no fabricated win) + lossless raw
// -----------------------------------------------------------------------------

void test_random_honest() {
    using namespace cyber_llama::kvstack;
    const uint32_t T = 32, D = 32;
    const std::vector<float> rnd = make_random(T, D, 0xC0FFEE99887766ULL);

    StackConfig cfg;
    cfg.max_rel_error = 0.01;
    cfg.bits_ladder = {2u, 4u, 8u};
    cfg.rank_ladder = {1u, 2u, 3u, 4u};
    cfg.block_sizes = {32u, 64u};
    cfg.entropy_block_sizes = {256u, 4096u};
    cfg.outlier_k_ladder = {2u, 4u};
    cfg.max_rank = 4u;
    cfg.max_candidates = 512u;
    const Encoded e = compress_block(rnd, T, D, cfg);
    CHECK(e.status == StackStatus::Ok);
    CHECK(e.stats.error_measured);
    CHECK(e.stats.rel_frobenius_error <= cfg.max_rel_error + 1e-9);
    CHECK(e.stats.wire_bytes == e.wire.size());
    CHECK(e.stats.wire_bytes == e.stats.envelope_bytes + e.stats.payload_bytes);
    std::vector<float> rec;
    CHECK(decode_block(e.wire, rec) == StackStatus::Ok);
    CHECK(rec.size() == rnd.size());
    const double measured = rel_error(rnd, rec);
    CHECK(measured <= cfg.max_rel_error + 1e-9);
    CHECK(std::fabs(measured - e.stats.rel_frobenius_error) < 1e-12);
    const StackReceipt rc = stack_make_receipt(e.wire.data(), e.wire.size());
    CHECK(rc.valid);
    CHECK(stack_verify_receipt(rc));
    CHECK(std::fabs(rc.reported_rel_error - measured) < 1e-12);

    // Honest parity/negative: on uniform random data the composed Split family
    // does not beat the best individual baseline; the stack selects a simpler
    // codec (or raw) and never claims a synthetic win.
    const BaselinePoint astr = direct_astr(rnd, T, D, cfg.max_rel_error, "astr");
    const std::vector<BaselinePoint> kq = kvql_points(rnd, T, D);
    const std::vector<BaselinePoint> ke = kvec_points(rnd, T, D);
    const BaselinePoint kvql = best_at_error(kq, cfg.max_rel_error, "kvql");
    const BaselinePoint kvec = best_at_error(ke, cfg.max_rel_error, "kvec");
    uint64_t best_base = std::numeric_limits<uint64_t>::max();
    if (astr.ok) best_base = std::min(best_base, astr.bytes);
    if (kvql.ok) best_base = std::min(best_base, kvql.bytes);
    if (kvec.ok) best_base = std::min(best_base, kvec.bytes);
    CHECK(best_base != std::numeric_limits<uint64_t>::max());
    CHECK_MSG(e.stats.top_codec != StackTopCodec::Split,
              "unexpected Split win on random fixture: " + e.stats.plan);
    // Stack wire includes envelope overhead over the direct baseline codec.
    CHECK_MSG(e.stats.wire_bytes >= best_base,
              "stack=" + std::to_string(e.stats.wire_bytes) +
              " best_base=" + std::to_string(best_base));

    // Forced lossless on random floats: raw fallback, exact bits, honest
    // overhead (never smaller than raw, never silently lossy).
    StackConfig lossless_cfg = cfg;
    lossless_cfg.force_lossless = true;
    const Encoded raw = compress_block(rnd, T, D, lossless_cfg);
    CHECK(raw.status == StackStatus::Ok);
    CHECK(raw.stats.top_codec == StackTopCodec::Raw);
    CHECK(raw.stats.lossless);
    CHECK(raw.stats.fallback_used);
    CHECK(raw.stats.rel_frobenius_error == 0.0);
    CHECK(raw.stats.wire_bytes == raw.stats.raw_bytes + raw.stats.envelope_bytes);
    CHECK(raw.wire.size() == raw.stats.wire_bytes);
    CHECK(raw.stats.wire_bytes > raw.stats.raw_bytes);
    std::vector<float> raw_rec;
    CHECK(decode_block(raw.wire, raw_rec) == StackStatus::Ok);
    CHECK(bit_equal(rnd, raw_rec));
}

} // namespace

int main() {
    using namespace cyber_llama::kvstack;
    test_contract_and_guards();

    const uint32_t T = 64, D = 64;
    const std::vector<float> fixture = make_lowrank_sparse(T, D);
    const StackConfig cfg = main_fixture_config();
    const Encoded enc = compress_block(fixture, T, D, cfg);
    test_composed_fixture(fixture, T, D, cfg, enc);
    test_determinism(fixture, T, D, cfg, enc);
    test_tamper_and_truncation(enc.wire);
    test_fallback_and_controls();
    test_family_roundtrips();
    test_multihead();
    test_random_honest();

    std::printf("test_kv_compression_stack: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
