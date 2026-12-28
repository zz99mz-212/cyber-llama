// Standalone C++17 unit test for cyber_llama::kvb (KV transfer bridge).
// Zero external test framework dependencies.
//
// SYNTHETIC ONLY: every KV tensor, head geometry and low-rank relation below
// is generated deterministically for testing. No real model weights, no real
// model claims, and no quantum claim are made.
//
// Covers: deterministic fit (Ridge / LowRankProcrustes / Linear), low-rank
// rotated/scaled synthetic relation with different head counts, head dims and
// rotary bases, reconstruction + attention-proxy controls (bridge vs
// no-transfer vs matched random vs recompute oracle), OOD/low-confidence
// rejection with typed fallback, rights/isolation/session/authority gates,
// graft/fork provenance, serialization/tamper/truncation/shape/rank/scale
// guards, canonical params/receipt SHA and determinism.

#include "cyber_llama/kv_bridge.hpp"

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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvb;

// Deterministic LCG, independent of module code.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    double unit() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) *
               (1.0 / 9007199254740992.0);
    }
    double range(double lo, double hi) { return lo + (hi - lo) * unit(); }
    double gauss() {
        const double u1 = std::max(1e-12, unit());
        const double u2 = unit();
        return std::sqrt(-2.0 * std::log(u1)) *
               std::cos(6.28318530717958647692 * u2);
    }
};

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool approx(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

void orthonormalize_cols(std::vector<double> & m, uint32_t rows,
                         uint32_t cols) {
    for (uint32_t j = 0; j < cols; ++j) {
        for (uint32_t p = 0; p < j; ++p) {
            double proj = 0.0;
            for (uint32_t i = 0; i < rows; ++i) {
                proj += m[static_cast<size_t>(i) * cols + j] *
                        m[static_cast<size_t>(i) * cols + p];
            }
            for (uint32_t i = 0; i < rows; ++i) {
                m[static_cast<size_t>(i) * cols + j] -=
                        proj * m[static_cast<size_t>(i) * cols + p];
            }
        }
        double nrm = 0.0;
        for (uint32_t i = 0; i < rows; ++i) {
            const double v = m[static_cast<size_t>(i) * cols + j];
            nrm += v * v;
        }
        nrm = std::sqrt(nrm);
        if (nrm > 1e-12) {
            for (uint32_t i = 0; i < rows; ++i) {
                m[static_cast<size_t>(i) * cols + j] /= nrm;
            }
        }
    }
}

struct LowRankRelation {
    uint32_t src_w = 0;
    uint32_t tgt_w = 0;
    uint32_t rank = 0;
    std::vector<double> W; // tgt_w x src_w
    std::vector<double> src_mean;
    std::vector<double> tgt_mean;
};

LowRankRelation make_relation(Rng & rng, uint32_t src_w, uint32_t tgt_w,
                              uint32_t rank,
                              const std::vector<double> & scales) {
    LowRankRelation rel;
    rel.src_w = src_w;
    rel.tgt_w = tgt_w;
    rel.rank = rank;
    std::vector<double> U(static_cast<size_t>(tgt_w) * rank);
    std::vector<double> V(static_cast<size_t>(src_w) * rank);
    for (double & v : U) {
        v = rng.gauss();
    }
    for (double & v : V) {
        v = rng.gauss();
    }
    orthonormalize_cols(U, tgt_w, rank);
    orthonormalize_cols(V, src_w, rank);
    rel.W.assign(static_cast<size_t>(tgt_w) * src_w, 0.0);
    for (uint32_t b = 0; b < tgt_w; ++b) {
        for (uint32_t a = 0; a < src_w; ++a) {
            double acc = 0.0;
            for (uint32_t j = 0; j < rank; ++j) {
                acc += U[static_cast<size_t>(b) * rank + j] * scales[j] *
                       V[static_cast<size_t>(a) * rank + j];
            }
            rel.W[static_cast<size_t>(b) * src_w + a] = acc;
        }
    }
    rel.src_mean.resize(src_w);
    rel.tgt_mean.resize(tgt_w);
    for (double & x : rel.src_mean) {
        x = rng.range(-0.6, 0.6);
    }
    for (double & x : rel.tgt_mean) {
        x = rng.range(-0.6, 0.6);
    }
    return rel;
}

struct SyntheticSet {
    KvBridgeSpec spec;
    KvPairedLayer train;
    KvPairedLayer heldout;
};

void apply_relation(const LowRankRelation & rel,
                    const std::vector<double> & latent,
                    std::vector<double> & out) {
    out.assign(rel.tgt_w, 0.0);
    for (uint32_t b = 0; b < rel.tgt_w; ++b) {
        double acc = rel.tgt_mean[b];
        for (uint32_t a = 0; a < rel.src_w; ++a) {
            acc += rel.W[static_cast<size_t>(b) * rel.src_w + a] *
                   latent[a];
        }
        out[b] = acc;
    }
}

SyntheticSet make_synthetic_set(uint64_t seed, uint32_t n_train,
                                uint32_t n_held) {
    Rng rng(seed);
    SyntheticSet s;
    s.spec.src.n_layers = 1;
    s.spec.src.n_heads = 2;      // src width 16
    s.spec.src.head_dim = 8;
    s.spec.src.rotary_base = 10000.0;
    s.spec.src.rotary_dim = 8;
    s.spec.src.gqa_group = 1;

    s.spec.tgt.n_layers = 1;
    s.spec.tgt.n_heads = 3;      // tgt width 18 (dims + head count differ)
    s.spec.tgt.head_dim = 6;
    s.spec.tgt.rotary_base = 500000.0; // rotary base differs
    s.spec.tgt.rotary_dim = 6;
    s.spec.tgt.gqa_group = 1;

    const uint32_t src_w = kv_geometry_width(s.spec.src);
    const uint32_t tgt_w = kv_geometry_width(s.spec.tgt);
    const std::vector<double> scales = {2.2, 1.4, 0.9, 0.5};
    const LowRankRelation rel_k =
            make_relation(rng, src_w, tgt_w, 4, scales);
    const std::vector<double> scales_v = {1.8, 1.1, 0.7, 0.35};
    const LowRankRelation rel_v =
            make_relation(rng, src_w, tgt_w, 4, scales_v);

    auto fill = [&](KvPairedLayer & layer, uint32_t n, uint32_t pos_base) {
        layer.n_pairs = n;
        layer.positions.resize(n);
        layer.src_k.assign(static_cast<size_t>(n) * src_w, 0.0f);
        layer.src_v.assign(static_cast<size_t>(n) * src_w, 0.0f);
        layer.tgt_k.assign(static_cast<size_t>(n) * tgt_w, 0.0f);
        layer.tgt_v.assign(static_cast<size_t>(n) * tgt_w, 0.0f);
        for (uint32_t p = 0; p < n; ++p) {
            const uint32_t pos = (pos_base + p * 7u) % 4096u;
            layer.positions[p] = pos;
            std::vector<double> lk(src_w), lv(src_w);
            for (uint32_t i = 0; i < src_w; ++i) {
                lk[i] = rng.gauss();
                lv[i] = rng.gauss();
            }
            std::vector<double> zs(src_w), zt(tgt_w);
            for (uint32_t i = 0; i < src_w; ++i) {
                zs[i] = rel_k.src_mean[i] + lk[i];
            }
            std::vector<double> mapped;
            apply_relation(rel_k, lk, mapped);
            for (uint32_t b = 0; b < tgt_w; ++b) {
                zt[b] = mapped[b] + 0.008 * rng.gauss();
            }
            std::vector<float> raw_src_k(src_w);
            std::vector<float> raw_tgt_k(tgt_w);
            for (uint32_t i = 0; i < src_w; ++i) {
                raw_src_k[i] = static_cast<float>(zs[i]);
            }
            for (uint32_t b = 0; b < tgt_w; ++b) {
                raw_tgt_k[b] = static_cast<float>(zt[b]);
            }
            kv_apply_rotary(raw_src_k.data(), s.spec.src.n_heads,
                            s.spec.src.head_dim, s.spec.src.rotary_dim,
                            s.spec.src.rotary_base, pos, false);
            kv_apply_rotary(raw_tgt_k.data(), s.spec.tgt.n_heads,
                            s.spec.tgt.head_dim, s.spec.tgt.rotary_dim,
                            s.spec.tgt.rotary_base, pos, false);
            const size_t so = static_cast<size_t>(p) * src_w;
            const size_t to = static_cast<size_t>(p) * tgt_w;
            for (uint32_t i = 0; i < src_w; ++i) {
                layer.src_k[so + i] = raw_src_k[i];
                layer.src_v[so + i] =
                        static_cast<float>(rel_v.src_mean[i] + lv[i]);
            }
            std::vector<double> mapped_v;
            apply_relation(rel_v, lv, mapped_v);
            for (uint32_t b = 0; b < tgt_w; ++b) {
                layer.tgt_k[to + b] = raw_tgt_k[b];
                layer.tgt_v[to + b] = static_cast<float>(
                        mapped_v[b] + 0.008 * rng.gauss());
            }
        }
    };
    fill(s.train, n_train, 3u);
    fill(s.heldout, n_held, 1000u);
    return s;
}

KvAdapterConfig base_config(KvAdapterMethod method) {
    KvAdapterConfig cfg;
    cfg.method = method;
    cfg.ridge_lambda = 1e-4;
    cfg.max_rank = 8;
    cfg.min_pairs = 8;
    cfg.rank_tolerance = 1e-8;
    cfg.min_retained_energy = 0.90;
    cfg.ood_sigma = 3.0;
    cfg.min_scale_ratio = 1e-6;
    cfg.max_scale_ratio = 1e6;
    cfg.max_jacobi_sweeps = 60;
    cfg.rotary_align = true;
    return cfg;
}

KvTransferRequest make_request(const KvBridgeModel & model,
                              const KvPairedLayer & heldout,
                              uint32_t n_tokens) {
    (void) model;
    const uint32_t src_w = 16;
    const uint32_t tgt_w = 18;
    (void) tgt_w;
    KvTransferRequest req;
    req.layer = 0;
    req.n_tokens = n_tokens;
    req.src_k.assign(heldout.src_k.begin(),
                     heldout.src_k.begin() +
                     static_cast<size_t>(n_tokens) * src_w);
    req.src_v.assign(heldout.src_v.begin(),
                     heldout.src_v.begin() +
                     static_cast<size_t>(n_tokens) * src_w);
    req.positions.assign(heldout.positions.begin(),
                         heldout.positions.begin() + n_tokens);
    req.mode = KvTransferMode::Translate;
    req.rights.read_source_kv = true;
    req.rights.write_target_kv = true;
    req.authority.level = kKvAuthorityOperator;
    req.authority.signed_command = true;
    req.source.session_id = "sess-r232";
    req.target.session_id = "sess-r232";
    req.source.isolation_domain = "iso-r232";
    req.target.isolation_domain = "iso-r232";
    req.source.model_id = "synthetic-source-model";
    req.target.model_id = "synthetic-target-model";
    req.policy.min_confidence = 0.75;
    req.policy.allow_out_of_distribution = false;
    req.policy.require_signed_command = true;
    req.policy.allow_cross_session = false;
    req.policy.allow_cross_isolation = false;
    req.policy.min_authority = kKvAuthorityOperator;
    req.policy.fallback_on_reject = KvFallbackAction::RecomputeTargetKv;
    return req;
}

void print_metric(const char * tag, const KvControlMetrics & m) {
    std::printf("  [metric] %-20s bridge=%.5f no_transfer=%.5f "
                "random=%.5f bridge_attn=%.5f no_attn=%.5f rnd_attn=%.5f\n",
                tag, m.bridge_rel_error, m.no_transfer_rel_error,
                m.random_control_rel_error, m.bridge_attention_error,
                m.no_transfer_attention_error, m.random_attention_error);
}

void test_fit_controls_determinism() {
    const SyntheticSet s = make_synthetic_set(0x52320001ULL, 160u, 32u);
    const std::vector<KvPairedLayer> train_layers = {s.train};
    const uint32_t src_w = kv_geometry_width(s.spec.src);
    const uint32_t tgt_w = kv_geometry_width(s.spec.tgt);
    CHECK(src_w == 16u);
    CHECK(tgt_w == 18u);

    KvBridgeModel ridge_first;
    for (KvAdapterMethod method : {KvAdapterMethod::Ridge,
                                   KvAdapterMethod::LowRankProcrustes,
                                   KvAdapterMethod::Linear}) {
        const KvAdapterConfig cfg = base_config(method);
        KvBridgeModel model;
        const KvBridgeStatus fs = fit_kv_bridge(s.spec, cfg, train_layers,
                                                model);
        CHECK_MSG(fs == KvBridgeStatus::Ok,
                  std::string("method=") + kv_adapter_method_name(method) +
                          " reason=" + kv_bridge_status_reason(fs));
        CHECK(model.calibrated);
        CHECK(model.layers.size() == 1u);
        CHECK(model.layers[0].k.rank >= 4u);
        CHECK(model.layers[0].v.rank >= 4u);
        CHECK(model.layers[0].k.pairs == 160u);
        CHECK(verify_kv_bridge_model(model) == KvBridgeStatus::Ok);
        CHECK(is_hex64(model.params_sha));
        CHECK(is_hex64(model.dataset_sha));
        CHECK(model.layers[0].k.residual_rel_rms < 0.05);
        CHECK(model.layers[0].v.residual_rel_rms < 0.05);
        CHECK(model.layers[0].k.ood_maha_threshold > 0.0);
        CHECK(model.layers[0].k.scale_ratio > 0.0);

        KvControlMetrics m;
        CHECK(evaluate_kv_bridge_controls(model, 0, s.heldout, m) ==
              KvBridgeStatus::Ok);
        print_metric(kv_adapter_method_name(method), m);
        CHECK(m.bridge_rel_error < 0.05);
        CHECK(m.bridge_k_rel_error < 0.05);
        CHECK(m.bridge_v_rel_error < 0.05);
        CHECK(m.bridge_rel_error < 0.5 * m.no_transfer_rel_error);
        CHECK(m.bridge_rel_error < 0.5 * m.random_control_rel_error);
        CHECK(m.bridge_attention_error < 0.05);
        CHECK(m.bridge_attention_error < 0.5 * m.no_transfer_attention_error);
        CHECK(m.bridge_attention_error < 0.5 * m.random_attention_error);
        CHECK(m.recompute_oracle_rel_error == 0.0);
        CHECK(m.recompute_oracle_attention_error == 0.0);
        CHECK(m.no_transfer_rel_error > 0.0);
        CHECK(m.random_control_rel_error > 0.0);

        // Deterministic map on one held-out token + reconstruction check.
        std::vector<float> mapped_k, mapped_v;
        KvTransferConfidence ck;
        const KvBridgeStatus mk = map_kv_vector(
                model, 0, KvChannel::Key, s.heldout.src_k.data(), src_w,
                s.heldout.positions[0], mapped_k, &ck);
        CHECK(mk == KvBridgeStatus::Ok);
        CHECK(mapped_k.size() == tgt_w);
        CHECK(ck.status == KvBridgeStatus::Ok);
        CHECK(ck.in_distribution);
        CHECK(ck.confidence > 0.5);
        CHECK(map_kv_vector(model, 0, KvChannel::Value,
                            s.heldout.src_v.data(), src_w,
                            s.heldout.positions[0], mapped_v, nullptr) ==
              KvBridgeStatus::Ok);
        CHECK(mapped_v.size() == tgt_w);
        std::vector<float> mapped_k2;
        CHECK(map_kv_vector(model, 0, KvChannel::Key,
                            s.heldout.src_k.data(), src_w,
                            s.heldout.positions[0], mapped_k2, nullptr) ==
              KvBridgeStatus::Ok);
        CHECK(mapped_k == mapped_k2);

        double ek = 0.0;
        double ek2 = 0.0;
        for (uint32_t i = 0; i < tgt_w; ++i) {
            const double d = mapped_k[i] - s.heldout.tgt_k[i];
            ek += d * d;
            ek2 += static_cast<double>(s.heldout.tgt_k[i]) *
                   s.heldout.tgt_k[i];
        }
        CHECK(std::sqrt(ek / ek2) < 0.10);

        if (method == KvAdapterMethod::Ridge) {
            ridge_first = model;
        }
    }

    // Determinism: identical synthetic input -> bit-identical parameters/SHA.
    KvBridgeModel ridge_second;
    CHECK(fit_kv_bridge(s.spec, base_config(KvAdapterMethod::Ridge),
                        train_layers, ridge_second) == KvBridgeStatus::Ok);
    CHECK(ridge_second.params_sha == ridge_first.params_sha);
    CHECK(ridge_second.dataset_sha == ridge_first.dataset_sha);
    CHECK(kv_bridge_params_canonical_json(ridge_second) ==
          kv_bridge_params_canonical_json(ridge_first));
    CHECK(kv_bridge_params_sha256(ridge_second) == ridge_first.params_sha);
    CHECK(ridge_second.layers[0].k.map == ridge_first.layers[0].k.map);
    CHECK(ridge_second.layers[0].v.map == ridge_first.layers[0].v.map);
    CHECK(std::string(kv_bridge_execution_class()) == "classical-cpu");
    CHECK(std::string(kv_adapter_method_name(KvAdapterMethod::Ridge)) ==
          "ridge");
    CHECK(std::string(kv_transfer_mode_name(KvTransferMode::Fork)) == "fork");
    CHECK(std::string(kv_fallback_action_name(
                  KvFallbackAction::TranslateText)) == "translate-text");

    // Rotary helper round-trip.
    std::vector<float> rot(2u * 8u);
    Rng rng(0x7777ULL);
    for (float & x : rot) {
        x = static_cast<float>(rng.range(-2.0, 2.0));
    }
    const std::vector<float> original = rot;
    kv_apply_rotary(rot.data(), 2u, 8u, 8u, 100000.0, 37u, false);
    kv_apply_rotary(rot.data(), 2u, 8u, 8u, 100000.0, 37u, true);
    double max_diff = 0.0;
    for (size_t i = 0; i < rot.size(); ++i) {
        max_diff = std::max(max_diff,
                            std::fabs(static_cast<double>(rot[i]) -
                                      static_cast<double>(original[i])));
    }
    CHECK(max_diff < 1e-5);
}

void test_fit_guards_and_nodata() {
    const SyntheticSet s = make_synthetic_set(0x52320002ULL, 40u, 8u);
    const std::vector<KvPairedLayer> layers = {s.train};

    KvBridgeModel m;
    KvBridgeStatus st = fit_kv_bridge(s.spec,
                                      base_config(KvAdapterMethod::Ridge),
                                      {}, m);
    CHECK(st == KvBridgeStatus::EmptyInput);
    CHECK(!m.calibrated);
    CHECK(m.fit_status == KvBridgeStatus::EmptyInput);
    CHECK(std::string(kv_bridge_status_reason(st)) ==
          "NODATA:kv-bridge-empty-input");
    CHECK(verify_kv_bridge_model(m) == KvBridgeStatus::NotCalibrated);

    // Insufficient pairs.
    KvPairedLayer tiny = s.train;
    tiny.n_pairs = 4u;
    const uint32_t src_w = kv_geometry_width(s.spec.src);
    const uint32_t tgt_w = kv_geometry_width(s.spec.tgt);
    tiny.src_k.resize(static_cast<size_t>(4u) * src_w);
    tiny.src_v.resize(static_cast<size_t>(4u) * src_w);
    tiny.tgt_k.resize(static_cast<size_t>(4u) * tgt_w);
    tiny.tgt_v.resize(static_cast<size_t>(4u) * tgt_w);
    tiny.positions.resize(4u);
    st = fit_kv_bridge(s.spec, base_config(KvAdapterMethod::Ridge),
                       {tiny}, m);
    CHECK(st == KvBridgeStatus::InsufficientPairs);
    CHECK(!m.calibrated);
    CHECK(std::string(kv_bridge_status_reason(st)) ==
          "NODATA:kv-bridge-insufficient-pairs");

    // Shape mismatch in training vectors.
    KvPairedLayer bad = s.train;
    bad.src_k.pop_back();
    st = fit_kv_bridge(s.spec, base_config(KvAdapterMethod::Ridge),
                       {bad}, m);
    CHECK(st == KvBridgeStatus::ShapeMismatch);
    CHECK(!m.calibrated);

    // Non-finite input.
    KvPairedLayer nan_layer = s.train;
    nan_layer.src_v[3] = std::numeric_limits<float>::quiet_NaN();
    st = fit_kv_bridge(s.spec, base_config(KvAdapterMethod::Ridge),
                       {nan_layer}, m);
    CHECK(st == KvBridgeStatus::NonFiniteInput);
    CHECK(!m.calibrated);
    CHECK(std::string(kv_bridge_status_reason(st)) ==
          "RED:kv-bridge-non-finite");

    // Degenerate constant data.
    KvPairedLayer zero = s.train;
    std::fill(zero.src_k.begin(), zero.src_k.end(), 0.25f);
    std::fill(zero.tgt_k.begin(), zero.tgt_k.end(), 0.25f);
    std::fill(zero.positions.begin(), zero.positions.end(), 0u);
    st = fit_kv_bridge(s.spec, base_config(KvAdapterMethod::Ridge),
                       {zero}, m);
    CHECK(st == KvBridgeStatus::Degenerate);
    CHECK(!m.calibrated);
    CHECK(std::string(kv_bridge_status_reason(st)) ==
          "NODATA:kv-bridge-degenerate");

    // Invalid config / geometry.
    KvAdapterConfig bad_cfg = base_config(KvAdapterMethod::Ridge);
    bad_cfg.max_rank = 0u;
    st = fit_kv_bridge(s.spec, bad_cfg, layers, m);
    CHECK(st == KvBridgeStatus::InvalidArgument);
    KvBridgeSpec bad_spec = s.spec;
    bad_spec.src.rotary_dim = bad_spec.src.head_dim + 1u;
    st = fit_kv_bridge(bad_spec, base_config(KvAdapterMethod::Ridge),
                       layers, m);
    CHECK(st == KvBridgeStatus::InvalidArgument);

    // Rank guard: rank-4 data capped to rank 1 with high energy floor.
    KvAdapterConfig rank_cfg = base_config(
            KvAdapterMethod::LowRankProcrustes);
    rank_cfg.max_rank = 1u;
    rank_cfg.min_retained_energy = 0.90;
    st = fit_kv_bridge(s.spec, rank_cfg, layers, m);
    CHECK(st == KvBridgeStatus::RankInvalid);
    CHECK(!m.calibrated);
    CHECK(std::string(kv_bridge_status_reason(st)) ==
          "RED:kv-bridge-rank-invalid");

    // Scale guard: actual target/source scale rejected by config envelope.
    KvAdapterConfig scale_cfg = base_config(KvAdapterMethod::Ridge);
    scale_cfg.min_scale_ratio = 2.0;
    scale_cfg.max_scale_ratio = 4.0;
    st = fit_kv_bridge(s.spec, scale_cfg, layers, m);
    CHECK(st == KvBridgeStatus::ScaleInvalid);
    CHECK(!m.calibrated);
    CHECK(std::string(kv_bridge_status_reason(st)) ==
          "RED:kv-bridge-scale-invalid");

    // Multi-layer shape guard + per-layer fit.
    KvBridgeSpec spec2 = s.spec;
    spec2.src.n_layers = 2;
    spec2.tgt.n_layers = 2;
    KvBridgeModel m2;
    CHECK(fit_kv_bridge(spec2, base_config(KvAdapterMethod::Ridge),
                        {s.train, s.train}, m2) == KvBridgeStatus::Ok);
    CHECK(m2.layers.size() == 2u);
    CHECK(verify_kv_bridge_model(m2) == KvBridgeStatus::Ok);
    st = fit_kv_bridge(spec2, base_config(KvAdapterMethod::Ridge),
                       {s.train}, m2);
    CHECK(st == KvBridgeStatus::ShapeMismatch);
    KvControlMetrics cm;
    CHECK(evaluate_kv_bridge_controls(m2, 1, s.heldout, cm) ==
          KvBridgeStatus::NotCalibrated);
}

void test_serialization_tamper_shape() {
    const SyntheticSet s = make_synthetic_set(0x52320003ULL, 80u, 16u);
    KvBridgeModel model;
    CHECK(fit_kv_bridge(s.spec, base_config(KvAdapterMethod::Ridge),
                        {s.train}, model) == KvBridgeStatus::Ok);
    const uint32_t src_w = kv_geometry_width(s.spec.src);

    std::vector<uint8_t> wire;
    CHECK(serialize_kv_bridge(model, wire) == KvBridgeStatus::Ok);
    CHECK(wire.size() > 48u);
    CHECK(wire[0] == 'K' && wire[1] == 'V' && wire[2] == 'B' &&
          wire[3] == '1');

    KvBridgeModel restored;
    CHECK(deserialize_kv_bridge(wire.data(), wire.size(), restored) ==
          KvBridgeStatus::Ok);
    CHECK(verify_kv_bridge_model(restored) == KvBridgeStatus::Ok);
    CHECK(restored.params_sha == model.params_sha);
    CHECK(kv_bridge_params_canonical_json(restored) ==
          kv_bridge_params_canonical_json(model));
    CHECK(restored.layers[0].k.map == model.layers[0].k.map);
    std::vector<float> a, b;
    KvTransferConfidence ca, cb;
    CHECK(map_kv_vector(model, 0, KvChannel::Key, s.heldout.src_k.data(),
                        src_w, s.heldout.positions[0], a, &ca) ==
          KvBridgeStatus::Ok);
    CHECK(map_kv_vector(restored, 0, KvChannel::Key, s.heldout.src_k.data(),
                        src_w, s.heldout.positions[0], b, &cb) ==
          KvBridgeStatus::Ok);
    CHECK(a == b);
    CHECK(approx(ca.confidence, cb.confidence, 0.0));

    // Tamper payload byte -> wire SHA mismatch.
    std::vector<uint8_t> tw = wire;
    tw[wire.size() / 2u] ^= 0x01u;
    KvBridgeModel bad;
    CHECK(deserialize_kv_bridge(tw.data(), tw.size(), bad) ==
          KvBridgeStatus::TamperDetected);
    // Tamper wire SHA byte.
    tw = wire;
    tw[20] ^= 0x04u;
    CHECK(deserialize_kv_bridge(tw.data(), tw.size(), bad) ==
          KvBridgeStatus::TamperDetected);
    // Bad magic.
    tw = wire;
    tw[0] = 'X';
    CHECK(deserialize_kv_bridge(tw.data(), tw.size(), bad) ==
          KvBridgeStatus::SerializationError);
    // Trailing byte.
    tw = wire;
    tw.push_back(0u);
    CHECK(deserialize_kv_bridge(tw.data(), tw.size(), bad) ==
          KvBridgeStatus::SerializationError);

    // Truncation guards.
    CHECK(deserialize_kv_bridge(nullptr, 0u, bad) ==
          KvBridgeStatus::Truncated);
    CHECK(deserialize_kv_bridge(wire.data(), 47u, bad) ==
          KvBridgeStatus::Truncated);
    CHECK(deserialize_kv_bridge(wire.data(), wire.size() - 1u, bad) ==
          KvBridgeStatus::Truncated);
    CHECK(deserialize_kv_bridge(nullptr, 10u, bad) ==
          KvBridgeStatus::InvalidArgument);
    CHECK(bad.fit_status == KvBridgeStatus::InvalidArgument);

    // Parameter tamper + shape/rank/scale guards on a verified model.
    KvBridgeModel tm = model;
    tm.layers[0].k.map[0] += 0.25;
    CHECK(verify_kv_bridge_model(tm) == KvBridgeStatus::TamperDetected);
    std::vector<uint8_t> tmp;
    CHECK(serialize_kv_bridge(tm, tmp) == KvBridgeStatus::TamperDetected);

    tm = model;
    tm.layers[0].k.map.pop_back();
    CHECK(verify_kv_bridge_model(tm) == KvBridgeStatus::ShapeMismatch);

    tm = model;
    tm.layers[0].k.rank = 0u;
    tm.layers[0].k.singular_values.clear();
    CHECK(verify_kv_bridge_model(tm) == KvBridgeStatus::RankInvalid);

    tm = model;
    tm.layers[0].k.scale_ratio = 1e12;
    CHECK(verify_kv_bridge_model(tm) == KvBridgeStatus::ScaleInvalid);

    tm = model;
    tm.layers[0].k.map[1] = std::numeric_limits<double>::quiet_NaN();
    CHECK(verify_kv_bridge_model(tm) == KvBridgeStatus::NonFiniteInput);

    tm = model;
    tm.params_sha[0] = (tm.params_sha[0] == '0') ? '1' : '0';
    CHECK(verify_kv_bridge_model(tm) == KvBridgeStatus::TamperDetected);

    tm = model;
    tm.layers[0].v.src_width += 1u;
    CHECK(verify_kv_bridge_model(tm) == KvBridgeStatus::ShapeMismatch);

    // API shape guards.
    std::vector<float> out;
    CHECK(map_kv_vector(model, 0, KvChannel::Key, s.heldout.src_k.data(),
                        src_w - 1u, 0u, out, nullptr) ==
          KvBridgeStatus::ShapeMismatch);
    CHECK(out.empty());
    CHECK(map_kv_vector(model, 1, KvChannel::Key, s.heldout.src_k.data(),
                        src_w, 0u, out, nullptr) ==
          KvBridgeStatus::InvalidArgument);
    std::vector<float> nan_src(src_w, 0.0f);
    nan_src[0] = std::numeric_limits<float>::infinity();
    CHECK(map_kv_vector(model, 0, KvChannel::Key, nan_src.data(), src_w,
                        0u, out, nullptr) == KvBridgeStatus::NonFiniteInput);
    KvControlMetrics cm;
    KvPairedLayer bad_held = s.heldout;
    bad_held.tgt_v.pop_back();
    CHECK(evaluate_kv_bridge_controls(model, 0, bad_held, cm) ==
          KvBridgeStatus::ShapeMismatch);
}

void test_transfer_gates_modes_fallback() {
    const SyntheticSet s = make_synthetic_set(0x52320004ULL, 120u, 24u);
    KvBridgeModel model;
    CHECK(fit_kv_bridge(s.spec, base_config(KvAdapterMethod::Ridge),
                        {s.train}, model) == KvBridgeStatus::Ok);
    const uint32_t src_w = kv_geometry_width(s.spec.src);
    const uint32_t tgt_w = kv_geometry_width(s.spec.tgt);
    const uint32_t n_tok = 6u;
    const KvTransferRequest base = make_request(model, s.heldout, n_tok);

    KvTransferResult res;
    CHECK(transfer_kv_block(model, base, res) == KvBridgeStatus::Ok);
    CHECK(res.status == KvBridgeStatus::Ok);
    CHECK(res.applied);
    CHECK(res.fallback == KvFallbackAction::None);
    CHECK(res.reason == "OK");
    CHECK(res.mapped_k.size() == static_cast<size_t>(n_tok) * tgt_w);
    CHECK(res.mapped_v.size() == static_cast<size_t>(n_tok) * tgt_w);
    CHECK(res.token_confidence.size() == n_tok);
    CHECK(res.in_distribution_tokens == n_tok);
    CHECK(res.rejected_tokens == 0u);
    CHECK(res.min_confidence > 0.5);
    CHECK(res.mean_confidence >= res.min_confidence);
    CHECK(is_hex64(res.provenance.input_sha));
    CHECK(is_hex64(res.provenance.output_sha));
    CHECK(is_hex64(res.provenance.receipt_sha));
    CHECK(res.provenance.model_params_sha == model.params_sha);
    CHECK(res.provenance.mode == KvTransferMode::Translate);
    CHECK(!res.provenance.grafted && !res.provenance.forked);
    CHECK(res.provenance.source_session == "sess-r232");
    CHECK(res.provenance.target_session == "sess-r232");

    // Mapped K/V reconstruct the held-out raw target within tolerance.
    double ek = 0.0, ek2 = 0.0, ev = 0.0, ev2 = 0.0;
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t i = 0; i < tgt_w; ++i) {
            const size_t idx = static_cast<size_t>(t) * tgt_w + i;
            const double dk = res.mapped_k[idx] - s.heldout.tgt_k[idx];
            const double dv = res.mapped_v[idx] - s.heldout.tgt_v[idx];
            ek += dk * dk;
            ev += dv * dv;
            ek2 += static_cast<double>(s.heldout.tgt_k[idx]) *
                   s.heldout.tgt_k[idx];
            ev2 += static_cast<double>(s.heldout.tgt_v[idx]) *
                   s.heldout.tgt_v[idx];
        }
    }
    CHECK(std::sqrt(ek / ek2) < 0.10);
    CHECK(std::sqrt(ev / ev2) < 0.10);

    // Receipt canonical JSON / SHA.
    KvBridgeReceipt receipt;
    CHECK(emit_kv_bridge_receipt(res, receipt) == KvBridgeStatus::Ok);
    CHECK(receipt.applied);
    CHECK(receipt.status_reason == "OK");
    CHECK(is_hex64(receipt.receipt_sha));
    const std::string pre = kv_bridge_receipt_preimage_json(receipt);
    CHECK(pre.find("receipt_sha") == std::string::npos);
    CHECK(kv_bridge_sha256_hex(pre.data(), pre.size()) ==
          receipt.receipt_sha);
    const std::string full = kv_bridge_receipt_canonical_json(receipt);
    CHECK(full.find("\"receipt_sha\":\"") != std::string::npos);
    KvBridgeReceipt receipt2;
    CHECK(emit_kv_bridge_receipt(res, receipt2) == KvBridgeStatus::Ok);
    CHECK(receipt2.receipt_sha == receipt.receipt_sha);
    CHECK(kv_bridge_receipt_canonical_json(receipt2) == full);

    // Rights gates.
    KvTransferRequest r = base;
    r.rights.read_source_kv = false;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::RightsDenied);
    CHECK(!res.applied && res.mapped_k.empty() && res.mapped_v.empty());
    CHECK(res.reason == "RED:kv-bridge-rights-denied");
    r = base;
    r.rights.write_target_kv = false;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::RightsDenied);

    // Graft mode requires graft_target right + provenance.
    r = base;
    r.mode = KvTransferMode::Graft;
    r.rights.graft_target = false;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::RightsDenied);
    r.rights.graft_target = true;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::Ok);
    CHECK(res.provenance.grafted && !res.provenance.forked);

    // Fork mode requires fork_session right + may branch to new session.
    r = base;
    r.mode = KvTransferMode::Fork;
    r.rights.fork_session = false;
    r.target.session_id = "sess-r232-fork";
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::ForkDenied);
    CHECK(!res.applied && res.mapped_k.empty());
    r.rights.fork_session = true;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::Ok);
    CHECK(res.provenance.forked && !res.provenance.grafted);
    CHECK(res.provenance.target_session == "sess-r232-fork");

    // Isolation gates.
    r = base;
    r.source.quarantined = true;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::IsolationDenied);
    r = base;
    r.source.isolation_domain.clear();
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::IsolationDenied);
    r = base;
    r.source.isolation_domain = "iso-other";
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::IsolationDenied);
    CHECK(res.reason == "RED:kv-bridge-isolation-denied");
    r.policy.allow_cross_isolation = true;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::Ok);

    // Session gate.
    r = base;
    r.target.session_id = "sess-other";
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::SessionDenied);
    CHECK(res.reason == "RED:kv-bridge-session-denied");
    r.policy.allow_cross_session = true;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::Ok);

    // Authority / signed-command gate.
    r = base;
    r.authority.level = kKvAuthorityObserver;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::AuthorityDenied);
    r = base;
    r.authority.signed_command = false;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::AuthorityDenied);
    CHECK(res.reason == "RED:kv-bridge-authority-denied");
    r.policy.require_signed_command = false;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::Ok);

    // Shape/empty guards on transfer.
    r = base;
    r.src_k.pop_back();
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::ShapeMismatch);
    r = base;
    r.n_tokens = 0u;
    r.src_k.clear();
    r.src_v.clear();
    r.positions.clear();
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::EmptyInput);
    CHECK(res.reason == "NODATA:kv-bridge-empty-input");
    r = base;
    r.layer = 1u;
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::InvalidArgument);
    r = base;
    r.src_k[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(transfer_kv_block(model, r, res) == KvBridgeStatus::NonFiniteInput);

    // Uncalibrated model -> typed NODATA, no fallback.
    KvBridgeModel empty_model;
    CHECK(transfer_kv_block(empty_model, base, res) ==
          KvBridgeStatus::NotCalibrated);
    CHECK(res.reason == "NODATA:kv-bridge-not-calibrated");
    CHECK(!res.applied && res.fallback == KvFallbackAction::None);

    // OOD rejection: shift a whole source token far outside training support.
    r = base;
    for (uint32_t i = 0; i < src_w; ++i) {
        r.src_k[i] += 50.0f;
        r.src_v[i] += 50.0f;
    }
    CHECK(transfer_kv_block(model, r, res) ==
          KvBridgeStatus::OutOfDistribution);
    CHECK(!res.applied);
    CHECK(res.mapped_k.empty() && res.mapped_v.empty());
    CHECK(res.fallback == KvFallbackAction::RecomputeTargetKv);
    CHECK(res.reason == "RED:kv-bridge-out-of-distribution");
    CHECK(res.rejected_tokens == 1u);

    // OOD fallback action is policy-selectable (translate text).
    r.policy.fallback_on_reject = KvFallbackAction::TranslateText;
    CHECK(transfer_kv_block(model, r, res) ==
          KvBridgeStatus::OutOfDistribution);
    CHECK(res.fallback == KvFallbackAction::TranslateText);

    // Confidence estimator on OOD sample reports Ok + not in distribution.
    KvTransferConfidence ood_conf;
    CHECK(estimate_kv_confidence(model, 0, KvChannel::Key,
                                 r.src_k.data(), src_w,
                                 r.positions.empty() ? 0u : r.positions[0],
                                 ood_conf) == KvBridgeStatus::Ok);
    CHECK(ood_conf.status == KvBridgeStatus::Ok);
    CHECK(!ood_conf.in_distribution);
    CHECK(ood_conf.mahalanobis > ood_conf.ood_threshold);

    // Low-confidence rejection: valid in-distribution token but floor 1.0.
    r = base;
    KvTransferConfidence ck, cv;
    CHECK(estimate_kv_confidence(model, 0, KvChannel::Key,
                                 r.src_k.data(), src_w, r.positions[0],
                                 ck) == KvBridgeStatus::Ok);
    CHECK(estimate_kv_confidence(model, 0, KvChannel::Value,
                                 r.src_v.data(), src_w, r.positions[0],
                                 cv) == KvBridgeStatus::Ok);
    CHECK(ck.in_distribution && cv.in_distribution);
    CHECK(ck.confidence < 1.0 && cv.confidence < 1.0);
    r.policy.min_confidence = 1.0;
    CHECK(transfer_kv_block(model, r, res) ==
          KvBridgeStatus::LowConfidence);
    CHECK(!res.applied);
    CHECK(res.mapped_k.empty());
    CHECK(res.fallback == KvFallbackAction::RecomputeTargetKv);
    CHECK(res.reason == "RED:kv-bridge-low-confidence");
    CHECK(res.rejected_tokens == 1u);
}

} // namespace

int main() {
    std::printf("Synthetic-only KV transfer bridge tests (no quantum claim)\n");
    test_fit_controls_determinism();
    test_fit_guards_and_nodata();
    test_serialization_tamper_shape();
    test_transfer_gates_modes_fallback();
    std::printf("test_kv_bridge: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
